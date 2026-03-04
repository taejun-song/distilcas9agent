"""CLI entry point for distilcas9.

Provides subcommands: generate, optimize, evaluate, distill, grna.
All commands accept common options: --device, --seed, --config, --log-level.
"""

from __future__ import annotations

import json
from pathlib import Path

import click

from distilcas9.utils.config import PipelineConfig
from distilcas9.utils.logging import setup_logging


def _load_config(ctx: click.Context) -> PipelineConfig:
    """Load PipelineConfig from --config file or defaults."""
    config_path = ctx.obj.get("config")
    if config_path and Path(config_path).exists():
        cfg = PipelineConfig.load(config_path)
    else:
        cfg = PipelineConfig()

    # Override with CLI-level options
    if ctx.obj.get("seed") is not None:
        cfg.seed = ctx.obj["seed"]
        cfg.generation.seed = ctx.obj["seed"]
        cfg.rl.seed = ctx.obj["seed"]
    if ctx.obj.get("device") is not None:
        cfg.generation.device = ctx.obj["device"]
        cfg.rl.device = ctx.obj["device"]
        cfg.distillation.device = ctx.obj["device"]
    if ctx.obj.get("log_level") is not None:
        cfg.log_level = ctx.obj["log_level"]
    return cfg


@click.group()
@click.option("--device", default=None, help="GPU device (e.g. cuda:0)")
@click.option("--seed", type=int, default=None, help="Random seed for reproducibility")
@click.option("--config", default=None, help="JSON config file path")
@click.option(
    "--log-level",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False),
    default="INFO",
    help="Logging verbosity",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["json", "csv", "fasta"]),
    default=None,
    help="Output format preference",
)
@click.pass_context
def cli(
    ctx: click.Context,
    device: str | None,
    seed: int | None,
    config: str | None,
    log_level: str,
    output_format: str | None,
) -> None:
    """distilcas9 — De novo CRISPR-Cas9 variant design via distillation and RL."""
    ctx.ensure_object(dict)
    ctx.obj["device"] = device
    ctx.obj["seed"] = seed
    ctx.obj["config"] = config
    ctx.obj["log_level"] = log_level
    ctx.obj["output_format"] = output_format
    setup_logging(log_level)


# ---------------------------------------------------------------------------
# Subcommand stubs — each will be implemented in its own module
# ---------------------------------------------------------------------------


@cli.command()
@click.option("--length", type=int, default=1300, help="Target protein length")
@click.option("--batch-size", type=int, default=256, help="Number of candidates")
@click.option("--pam", default="NGG", help="Preferred PAM sequence")
@click.option("--topology", default=None, help="Domain topology constraint")
@click.option("--temperature", type=float, default=0.8, help="Sampling temperature")
@click.option("--output-dir", default="./output/generate", help="Output directory")
@click.option("--checkpoint", default=None, help="Student model checkpoint")
@click.pass_context
def generate(
    ctx: click.Context,
    length: int,
    batch_size: int,
    pam: str,
    topology: str | None,
    temperature: float,
    output_dir: str,
    checkpoint: str | None,
) -> None:
    """Generate novel Cas9 candidates (backbone + sequence)."""
    from distilcas9.cli.generate import run_generate

    cfg = _load_config(ctx)
    cfg.generation.target_length = length
    cfg.generation.batch_size = batch_size
    cfg.generation.pam_preferences = [p.strip() for p in pam.split(",")]
    cfg.generation.domain_topology = topology
    cfg.generation.temperature = temperature
    cfg.output_dir = output_dir
    run_generate(cfg, checkpoint_path=checkpoint)


@cli.command()
@click.option("--checkpoint", required=True, help="Student model checkpoint")
@click.option("--iterations", type=int, default=100, help="RL iterations")
@click.option("--batch-size", type=int, default=256, help="Candidates per iteration")
@click.option("--output-dir", default="./output/optimize", help="Output directory")
@click.option("--resume", is_flag=True, help="Resume from last checkpoint")
@click.pass_context
def optimize(
    ctx: click.Context,
    checkpoint: str,
    iterations: int,
    batch_size: int,
    output_dir: str,
    resume: bool,
) -> None:
    """Run the agentic RL optimization loop."""
    from distilcas9.cli.optimize import run_optimize

    cfg = _load_config(ctx)
    cfg.rl.max_iterations = iterations
    cfg.rl.batch_size = batch_size
    cfg.output_dir = output_dir
    run_optimize(cfg, checkpoint_path=checkpoint, resume=resume)


@cli.command()
@click.option("--sequences", required=True, help="Input FASTA file")
@click.option("--output-dir", default="./output/evaluate", help="Output directory")
@click.option(
    "--oracles",
    default="esmfold,proteinmpnn,pam_activity",
    help="Comma-separated oracle list (esmfold|simplefold|af3,proteinmpnn,pam_activity)",
)
@click.option("--reference-db", default=None, help="Reference Cas9 FASTA for novelty")
@click.pass_context
def evaluate(
    ctx: click.Context,
    sequences: str,
    output_dir: str,
    oracles: str,
    reference_db: str | None,
) -> None:
    """Score and rank Cas9 candidates through oracle pipeline."""
    from distilcas9.cli.evaluate import run_evaluate

    cfg = _load_config(ctx)
    cfg.output_dir = output_dir
    if reference_db:
        cfg.oracle.reference_db_path = reference_db
    run_evaluate(cfg, sequences_path=sequences, oracle_names=oracles.split(","))


@cli.command()
@click.option("--teacher-struct", default=None, help="RFdiffusion checkpoint path")
@click.option("--teacher-seq", default=None, help="ProGen2 checkpoint path")
@click.option("--teacher-if", default=None, help="ESM-IF1 checkpoint path")
@click.option("--data-dir", default="./data/crispr_atlas", help="CRISPR-Cas Atlas data directory")
@click.option("--output-dir", default="./models/student_v1", help="Output directory")
@click.option(
    "--strategy",
    type=click.Choice(["sid", "progressive", "logit_kl", "joint"]),
    default="joint",
    help="Distillation strategy",
)
@click.option("--steps", type=int, default=50000, help="Training steps")
@click.pass_context
def distill(
    ctx: click.Context,
    teacher_struct: str | None,
    teacher_seq: str | None,
    teacher_if: str | None,
    data_dir: str,
    output_dir: str,
    strategy: str,
    steps: int,
) -> None:
    """Distill teacher models into the student agent."""
    from distilcas9.cli.distill import run_distill

    cfg = _load_config(ctx)
    cfg.distillation.sid.total_training_steps = steps
    cfg.output_dir = output_dir
    run_distill(
        cfg,
        teacher_struct_path=teacher_struct,
        teacher_seq_path=teacher_seq,
        teacher_if_path=teacher_if,
        strategy=strategy,
        data_dir=data_dir,
    )


@cli.command()
@click.option("--cas9-sequences", required=True, help="Cas9 candidate FASTA")
@click.option("--target-genome", default="hg38", help="Target genome ID")
@click.option("--target-region", default=None, help="Genomic region (chr:start-end)")
@click.option("--top-k", type=int, default=5, help="Top gRNAs per candidate")
@click.option("--output-dir", default="./output/grna", help="Output directory")
@click.pass_context
def grna(
    ctx: click.Context,
    cas9_sequences: str,
    target_genome: str,
    target_region: str | None,
    top_k: int,
    output_dir: str,
) -> None:
    """Co-design guide RNAs for Cas9 candidates."""
    from distilcas9.cli.grna import run_grna

    cfg = _load_config(ctx)
    cfg.output_dir = output_dir
    run_grna(
        cfg,
        cas9_path=cas9_sequences,
        genome=target_genome,
        region=target_region,
        top_k=top_k,
    )


@cli.command()
@click.option("--checkpoint", default=None, help="Student model checkpoint (skip distill)")
@click.option("--max-iterations", type=int, default=10, help="Maximum pipeline iterations")
@click.option("--min-passing", type=int, default=1, help="Min passing candidates to stop")
@click.option("--composite-target", type=float, default=0.5, help="Min composite score")
@click.option("--rl-steps", type=int, default=10, help="RL optimization steps per iteration")
@click.option("--batch-size", type=int, default=64, help="Candidates per iteration")
@click.option("--length", type=int, default=1300, help="Target protein length")
@click.option("--temperature", type=float, default=0.8, help="Sampling temperature")
@click.option("--data-dir", default="./data/crispr_atlas", help="CRISPR-Cas Atlas data directory")
@click.option("--output-dir", default="./output/run", help="Output directory")
@click.option("--skip-distill", is_flag=True, help="Skip distillation (use random init)")
@click.option("--grna/--no-grna", default=False, help="Design gRNAs for passing candidates")
@click.option("--target-genome", default="hg38", help="Target genome for gRNA design")
@click.option("--target-region", default=None, help="Genomic region (chr:start-end)")
@click.pass_context
def run(
    ctx: click.Context,
    checkpoint: str | None,
    max_iterations: int,
    min_passing: int,
    composite_target: float,
    rl_steps: int,
    batch_size: int,
    length: int,
    temperature: float,
    data_dir: str,
    output_dir: str,
    skip_distill: bool,
    grna: bool,
    target_genome: str,
    target_region: str | None,
) -> None:
    """Run full autonomous pipeline: distill → generate → evaluate → RL → loop."""
    from distilcas9.cli.run import run_pipeline

    cfg = _load_config(ctx)
    cfg.generation.target_length = length
    cfg.generation.batch_size = batch_size
    cfg.generation.temperature = temperature
    cfg.output_dir = output_dir
    run_pipeline(
        cfg,
        checkpoint_path=checkpoint,
        max_iterations=max_iterations,
        min_passing=min_passing,
        composite_target=composite_target,
        rl_steps_per_iter=rl_steps,
        data_dir=data_dir,
        skip_distill=skip_distill,
        design_grna=grna,
        target_genome=target_genome,
        target_region=target_region,
    )


if __name__ == "__main__":
    cli()
