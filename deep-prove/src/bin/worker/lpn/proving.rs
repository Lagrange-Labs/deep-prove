use super::ModelFetcher;
use anyhow::{Context, anyhow, bail, ensure};
use base64::{Engine, prelude::BASE64_STANDARD};
use deep_prove::middleware::{llm, v1, v2};
use std::{collections::HashMap, sync::Arc};
use tenstore::GenStore;
use tracing::{Instrument, info, info_span, warn};
use zkml::{
    curve::ProvingCurve,
    graph::{
        executor::SequentialExecutor,
        partition::{Partition, PartitionScheduler},
    },
    iop::{context::VerifierContext, prover_graph::ProverGraphIO},
    model::{
        exec_graph::{
            ExecGraphIO, ExecGraphNode, SerializableGraphCtx, SerializablePartitionOutput,
        },
        llm::LLMVerifierContext,
    },
    parser::llm::Token,
};

type F<C> = <C as ProvingCurve>::F;
type Pcs<C> = <C as ProvingCurve>::Pcs;
type T = v2::T;
type ChunkPartition<'a, 'b, C> = Partition<ExecGraphNode<'a, 'b, F<C>, T, Pcs<C>>, usize>;
/// What a partition outputs, over the curve `C`.
type PartitionOutput<C> = SerializablePartitionOutput<F<C>, Pcs<C>>;

/// Execute a chunk job using chunk-based proving with GW mediated coordination.
///
/// This function handles both source partitions with initial inputs and
/// non-source partitions with dependency outputs from other chunks.
///
/// For non-source partitions, the dependency outputs are injected via
/// `set_child_partition_output` before execution can proceed.
#[tracing::instrument(
    name = "run_chunk_partition",
    skip_all,
    fields(plan_id = %chunk.plan_id, chunk_id = chunk.chunk_id, is_source = chunk.is_source)
)]
fn run_chunk_partition<C: ProvingCurve>(
    chunk: v2::ChunkPayload,
    tenstore: GenStore,
) -> anyhow::Result<Vec<u8>> {
    let ctx_bytes = chunk.ctx.as_bytes();

    info!(
        "run_chunk_partition: starting chunk {} (is_llm={}, requested_max_context={:?}, ctx_bytes len={}, partition len={})",
        chunk.chunk_id,
        chunk.is_llm(),
        chunk.max_context,
        ctx_bytes.len(),
        chunk.partition.len(),
    );

    let ctx: SerializableGraphCtx<F<C>, Pcs<C>> = {
        let _guard = info_span!("deserialize_ctx", bytes = ctx_bytes.len()).entered();
        rmp_serde::from_slice(ctx_bytes).context("failed to deserialize SerializableGraphCtx")?
    };

    // explicitly check consistency to avoid failures later which are harder to debug.
    if chunk.is_llm() {
        let requested_max_context = chunk.max_context.ok_or_else(|| {
            anyhow!(
                "missing max_context for LLM chunk {} (plan_id={})",
                chunk.chunk_id,
                chunk.plan_id
            )
        })?;
        let graph_ctx_max_context = ctx.engine().llm_max_context();

        ensure!(
            graph_ctx_max_context == Some(requested_max_context),
            "LLM max_context mismatch for chunk {} (plan_id={}): requested={}, graph_ctx={:?}",
            chunk.chunk_id,
            chunk.plan_id,
            requested_max_context,
            graph_ctx_max_context,
        );
    }

    let mut partitions: Vec<ChunkPartition<C>> = {
        let _guard = info_span!("deserialize_partitions").entered();
        rmp_serde::from_slice(
            &BASE64_STANDARD
                .decode(&chunk.partition)
                .context("failed to decode partition from Base64")?,
        )
        .context("failed to deserialize partitions")?
    };
    info!("deserialized {} partitions", partitions.len());

    // Attach the shared tensor store to partition inputs so that the
    // inference results are stored in a location accessible by other chunks.
    for partition in &mut partitions {
        for (_node_id, input) in partition.inputs.iter_mut() {
            input.attach_store(tenstore.clone());
        }
    }

    if !chunk.is_source && !chunk.dependency_outputs.is_empty() {
        partitions.retain(|p| !p.child_partition.is_empty());
    }

    // Create the partition scheduler with SequentialExecutor.
    let mut scheduler = {
        let _guard = info_span!("build_scheduler", num_partitions = partitions.len()).entered();
        let tenstore_for_ctx = tenstore.clone();
        PartitionScheduler::<_, _, SequentialExecutor>::new(
            partitions,
            ctx.to_full_ctx(tenstore_for_ctx),
            (),
        )?
    };

    // For non-source partitions, inject dependency outputs before execution
    if !chunk.is_source && !chunk.dependency_outputs.is_empty() {
        let _guard = info_span!(
            "inject_dependencies",
            num_deps = chunk.dependency_outputs.len()
        )
        .entered();

        for (dep_chunk_id, dep_output_b64) in &chunk.dependency_outputs {
            let decoded_bytes = BASE64_STANDARD.decode(dep_output_b64).with_context(|| {
                format!(
                    "failed to decode dependency output from chunk {}",
                    dep_chunk_id
                )
            })?;

            let all_outputs: Vec<PartitionOutput<C>> = postcard::from_bytes(&decoded_bytes)
                .with_context(|| {
                    format!("failed to deserialize outputs from chunk {}", dep_chunk_id)
                })?;

            let mut dependency_output = all_outputs
                .into_iter()
                .find(|out| out.to == Some(chunk.chunk_id))
                .with_context(|| {
                    format!(
                        "no output from chunk {} destined for chunk {}",
                        dep_chunk_id, chunk.chunk_id
                    )
                })?;

            // Attach the shared tensor store to deserialized outputs
            dependency_output.output.attach_store(tenstore.clone());

            scheduler
                .set_child_output(dependency_output.from, dependency_output.output)
                .with_context(|| {
                    format!("failed to set child output from chunk {}", dep_chunk_id)
                })?;
        }
    }

    // Execute partitions and collect outputs
    // Intermediate outputs (to != None) are destined for other partitions
    // Final outputs (to == None) represent completed computation (proof + IO)
    let (final_outputs, mut intermediate_outputs) = {
        let _guard = info_span!("execute_partitions").entered();
        let mut final_outputs: Vec<ExecGraphIO<F<C>, Pcs<C>>> = Vec::new();
        let mut intermediate_outputs: Vec<PartitionOutput<C>> = Vec::new();
        let mut partition_idx = 0u32;

        while !scheduler.is_done() {
            let outputs = {
                let _part_guard =
                    info_span!("run_partition", partition_idx, color = %scheduler.color).entered();
                scheduler.try_run_partition()?
            };
            if outputs.is_empty() {
                warn!(
                    "partition returned no outputs but is_done=false for chunk {}",
                    chunk.chunk_id
                );
                break;
            }

            for output in outputs {
                if output.is_final_output() {
                    final_outputs.push(output.output);
                } else {
                    intermediate_outputs.push(SerializablePartitionOutput::new(
                        output.from,
                        output.to,
                        output.output,
                    ));
                }
            }
            partition_idx += 1;
        }

        (final_outputs, intermediate_outputs)
    };

    if final_outputs.is_empty() && intermediate_outputs.is_empty() {
        bail!("chunk {} produced no outputs", chunk.chunk_id)
    }

    let _guard = info_span!(
        "serialize_outputs",
        num_final = final_outputs.len(),
        num_intermediate = intermediate_outputs.len()
    )
    .entered();

    for output in final_outputs {
        intermediate_outputs.push(SerializablePartitionOutput::new(
            chunk.chunk_id,
            None,
            output,
        ));
    }
    postcard::to_allocvec(&intermediate_outputs).context("failed to serialize chunk outputs")
}

/// Resolve context into [`v2::ChunkContext`] by fetching from S3 and mmap it.
async fn resolve_context(
    graph_ctx_key: &str,
    fetcher: &ModelFetcher,
    label: &str,
) -> anyhow::Result<v2::ChunkContext> {
    let span = info_span!("resolve_context", s3_key = graph_ctx_key);
    async {
        let mmap = fetcher
            .fetch_graph_context_mmap(graph_ctx_key)
            .await
            .with_context(|| format!("{}: fetching plan context from S3", label))?;
        info!("{}: mmap'd context ({} bytes)", label, mmap.len());
        Ok(v2::ChunkContext::new(Arc::new(mmap)))
    }
    .instrument(span)
    .await
}

pub(super) async fn process_job<C: ProvingCurve>(
    job: v2::GwToWorker,
    tenstore: GenStore,
    fetcher: &ModelFetcher,
) -> anyhow::Result<Vec<u8>> {
    let payload_type = match &job.payload {
        v2::JobPayload::Aggregation(_) => "aggregation",
        v2::JobPayload::Chunk(_) => "chunk",
    };
    info!("process_job: job_id={}, type={}", job.job_id, payload_type);

    match job.payload {
        // Handle aggregation jobs
        v2::JobPayload::Aggregation(ref agg_job) => {
            let span = info_span!(
                "process_aggregation",
                plan_id = %agg_job.plan_id,
                graph_ctx_key = %agg_job.graph_ctx_key,
                llm_max_context = ?agg_job.max_context
            );

            async {
                // Decode and process chunk outputs to extract ChunkProofs and ModelIO
                let (chunk_outputs_map, io) = {
                    let _guard = info_span!(
                        "decode_chunk_proofs",
                        num_chunks = agg_job.chunk_proofs.len()
                    )
                    .entered();

                    let mut chunk_outputs_map: HashMap<usize, Vec<PartitionOutput<C>>> =
                        HashMap::new();
                    let mut model_io: Option<zkml::IO<F<C>>> = None;

                    for (i, proof_b64) in agg_job.chunk_proofs.iter().enumerate() {
                        let outputs: Vec<PartitionOutput<C>> = postcard::from_bytes(
                            &BASE64_STANDARD
                                .decode(proof_b64)
                                .with_context(|| format!("failed to decode chunk proof {}", i))?,
                        )
                        .with_context(|| format!("failed to deserialize chunk {} outputs", i))?;

                        for output in &outputs {
                            if let ExecGraphIO::ModelIO(io) = &output.output
                                && model_io.is_none()
                            {
                                model_io = Some(io.clone());
                            }
                        }

                        for output in outputs {
                            chunk_outputs_map
                                .entry(output.from)
                                .or_default()
                                .push(output);
                        }
                    }

                    let io =
                        model_io.ok_or_else(|| anyhow!("no ModelIO found in chunk outputs"))?;
                    (chunk_outputs_map, io)
                };

                let ctx = resolve_context(&agg_job.graph_ctx_key, fetcher, "aggregation").await?;

                let aggregation_partition = agg_job
                    .aggregation_partition
                    .as_ref()
                    .ok_or_else(|| anyhow!("aggregation_partition is required"))?;

                let agg = v2::AggregationPayload::from_job(
                    agg_job.clone(),
                    ctx,
                    aggregation_partition.clone(),
                );
                let tenstore_for_agg = tenstore.with_run_id(&agg.plan_id);

                let chunk_payload = {
                    let _guard = info_span!(
                        "build_aggregation_payload",
                        num_chunk_outputs = chunk_outputs_map.len()
                    )
                    .entered();

                    let mut dependency_outputs: HashMap<String, String> = HashMap::new();

                    for (chunk_id, outputs) in &chunk_outputs_map {
                        if *chunk_id != 0 {
                            let mut chunk_proofs: Vec<_> = outputs
                                .iter()
                                .filter(|o| {
                                    matches!(
                                        &o.output,
                                        ExecGraphIO::Prover(ProverGraphIO::ChunkProof(_))
                                    ) && o.to == Some(0)
                                })
                                .cloned()
                                .collect();

                            for proof_output in &mut chunk_proofs {
                                proof_output.output.attach_store(tenstore_for_agg.clone());
                            }

                            if !chunk_proofs.is_empty() {
                                let serialized = postcard::to_allocvec(&chunk_proofs)
                                    .with_context(|| {
                                        format!("failed to serialize chunk {} outputs", chunk_id)
                                    })?;
                                dependency_outputs.insert(
                                    chunk_id.to_string(),
                                    BASE64_STANDARD.encode(&serialized),
                                );
                            }
                        }
                    }

                    v2::ChunkPayload {
                        plan_id: agg.plan_id.clone(),
                        chunk_id: 0,
                        partition: agg.aggregation_partition.clone(),
                        ctx: agg.ctx.clone(),
                        dependencies: dependency_outputs
                            .keys()
                            .filter_map(|k| k.parse().ok())
                            .collect(),
                        is_source: false,
                        dependency_outputs,
                        user_tokens: agg.user_tokens.clone(),
                        max_context: agg.max_context,
                    }
                };

                let result = tokio::task::spawn_blocking(move || {
                    run_chunk_partition::<C>(chunk_payload, tenstore_for_agg)
                })
                .await
                .context("aggregation partition task panicked")??;

                let _guard = info_span!("serialize_aggregated_proof").entered();

                let outputs: Vec<PartitionOutput<C>> = postcard::from_bytes(&result)
                    .context("failed to deserialize chunk 0 aggregation outputs")?;

                let proof = outputs
                    .into_iter()
                    .find_map(|output| {
                        if let ExecGraphIO::Prover(ProverGraphIO::FinalProof(p)) = output.output {
                            Some(p)
                        } else {
                            None
                        }
                    })
                    .ok_or_else(|| anyhow!("no FinalProof found in chunk 0 aggregation output"))?;

                if agg.is_llm() {
                    let user_tokens: Vec<Token> = agg
                        .user_tokens
                        .as_ref()
                        .ok_or_else(|| anyhow!("missing user_tokens for LLM aggregation"))?
                        .iter()
                        .map(|&t| Token::from(t as u64))
                        .collect();

                    let verifier_ctx: LLMVerifierContext<F<C>, Pcs<C>> = rmp_serde::from_slice(
                        &BASE64_STANDARD
                            .decode(&agg.serialized_verifier_ctx)
                            .context("failed to decode LLM verifier context")?,
                    )
                    .context("failed to deserialize LLM verifier context")?;

                    let outputs = vec![v1::LlmOutput::<C> {
                        outputs: vec![],
                        proof: llm::LlmProvable {
                            proof,
                            io,
                            ctx: verifier_ctx,
                            user_tokens,
                        },
                    }];
                    postcard::to_allocvec(&outputs)
                        .context("failed to serialize aggregated LLM proof")
                } else {
                    let verifier_ctx: VerifierContext<F<C>, Pcs<C>> = rmp_serde::from_slice(
                        &BASE64_STANDARD
                            .decode(&agg.serialized_verifier_ctx)
                            .context("failed to decode verifier context")?,
                    )
                    .context("failed to deserialize verifier context")?;

                    let outputs = vec![v1::Output::<C> {
                        outputs: vec![],
                        proof: v2::Provable {
                            proof,
                            io,
                            ctx: verifier_ctx,
                        },
                    }];
                    postcard::to_allocvec(&outputs).context("failed to serialize aggregated proof")
                }
            }
            .instrument(span)
            .await
        }

        // Handle chunk jobs
        v2::JobPayload::Chunk(job) => {
            let span = info_span!(
                "process_chunk",
                plan_id = %job.plan_id,
                chunk_id = job.chunk_id,
                graph_ctx_key = %job.graph_ctx_key,
                llm_max_context = ?job.max_context
            );

            async {
                let ctx = resolve_context(
                    &job.graph_ctx_key,
                    fetcher,
                    &format!("chunk {}", job.chunk_id),
                )
                .await?;

                // Convert wire struct to runtime struct
                let chunk = v2::ChunkPayload::from_job(job, ctx);

                // Set run_id from plan_id so all chunks share the same tensor store namespace
                let tenstore_for_chunk = tenstore.with_run_id(&chunk.plan_id);

                tokio::task::spawn_blocking(move || {
                    run_chunk_partition::<C>(chunk, tenstore_for_chunk)
                })
                .await
                .context("chunk partition task panicked")?
            }
            .instrument(span)
            .await
        }
    }
}
