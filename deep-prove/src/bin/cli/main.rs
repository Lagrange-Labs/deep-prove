use clap::{Parser, Subcommand};
use deep_prove::{middleware::v1::DeepProveRequest as DeepProveRequestV1, verify::VerifyOptions};
use redact::Secret;
use std::path::PathBuf;
use tracing::info_span;
use url::Url;

mod local;
mod lpn;

#[derive(Parser)]
#[command(version = deep_prove::get_version!(), about)]
struct Args {
    #[command(subcommand)]
    executor: Executor,
}

#[derive(Subcommand)]
enum Executor {
    /// Authenticate to a LPN gateway and store the authentication token.
    Authenticate {
        /// The URL of the LPN gateway.
        #[arg(short, long, env, default_value = "http://localhost:4000")]
        gw_url: Url,

        /// The client ETH private key.
        #[clap(short, long, env)]
        private_key: Secret<String>,

        /// Where to store the authentication token.
        #[clap(short, long, env, default_value = "lpn-token.txt")]
        token_path: PathBuf,
    },
    /// Interact with a LPN gateway with the HTTP.
    LpnHttp {
        /// The URL of the LPN gateway.
        #[arg(short, long, env, default_value = "http://localhost:4000")]
        gw_url: Url,

        /// How to authenticate to the LPN gateway.
        #[clap(flatten)]
        auth: AuthMethod,

        #[command(subcommand)]
        command: Command,
    },

    /// Interact with the API exposed by a prover.
    LocalApi {
        /// The root URL of the worker
        #[arg(short, long, env, default_value = "http://localhost:8080")]
        worker_url: Url,

        #[command(subcommand)]
        command: Command,
    },

    /// Verify that a proof is correct.
    Verify {
        /// The file containing the proof to verify.
        #[arg()]
        proof: PathBuf,

        #[command(flatten)]
        options: VerifyOptions,
    },
}

#[derive(clap::Args)]
#[group(required = true, multiple = false)]
pub struct AuthMethod {
    /// Authenticate to the LPN gateway with the provided token.
    #[clap(short, long, env)]
    pub token_path: Option<PathBuf>,
    /// Authenticate to the LPN gateway with this private key.
    #[clap(short, long, env)]
    pub private_key: Option<Secret<String>>,
}

#[derive(Subcommand)]
enum Command {
    /// Submit a model and its input to prove inference.
    Submit {
        /// Path to the ONNX file of the model to prove.
        #[arg(short = 'm', long)]
        onnx: PathBuf,

        /// Path to the inputs  to prove inference for.
        #[arg(short, long)]
        inputs: PathBuf,
    },

    /// Submit ONNX model inputs to be proved.
    OnnxRequest {
        /// The user-facing name of this request. Will default to a timestamp if not set.
        #[arg(short = 'p', long = "pretty")]
        pretty_name: Option<String>,

        /// The ID of the model to prove the inference for.
        #[arg(short, long)]
        model_id: usize,

        /// Path to the inputs to prove inference for.
        #[arg(short, long)]
        inputs: PathBuf,

        /// The maximal price to pay (in $LA) for the task to be executed.
        #[arg(long)]
        max_fee: u128,
    },

    /// Submit an LLM prompt to be proved.
    LlmRequest {
        /// The user-facing name of this request. Will default to a timestamp if not set.
        #[arg(short = 'p', long = "pretty")]
        pretty_name: Option<String>,

        /// The ID of the model to prove the inference for.
        #[arg(short, long)]
        model_id: usize,

        /// The prompt text for LLM inference.
        #[arg(long)]
        prompt: String,

        /// Maximum number of new tokens to generate.
        #[arg(long, default_value_t = 8)]
        max_new_tokens: usize,

        /// The maximal price to pay (in $LA) for the task to be executed.
        #[arg(long)]
        max_fee: u128,
    },

    /// If it has not yet been processed, cancel this task.
    Cancel {
        /// The UUID of the task to cancel.
        task_id: uuid::Uuid,
    },

    /// Fetch a generated proof, if any are available.
    Fetch {
        /// The file to write the proof to - if empty, use the proof ID.
        filename: Option<String>,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let _telemetry_guard = telemetry::setup_logging("deep-prove-cli", false);
    let args = Args::parse();

    match args.executor {
        Executor::Authenticate {
            gw_url,
            private_key,
            token_path,
        } => lpn::http::save_token(&gw_url, private_key.expose_secret(), &token_path).await,
        http_config @ Executor::LpnHttp { .. } => {
            let _span = info_span!("dp_cli_lpn_http").entered();
            lpn::http::connect(http_config).await
        }
        local_config @ Executor::LocalApi { .. } => {
            let _span = info_span!("dp_cli_local_api").entered();
            local::connect(local_config).await
        }
        Executor::Verify { proof, options } => {
            let _span = info_span!("dp_cli_verify", proof_path = %proof.display()).entered();
            deep_prove::verify::proof_file(&proof, &options)
        }
    }
}
