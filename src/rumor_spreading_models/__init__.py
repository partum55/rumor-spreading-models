import argparse


def main() -> None:
    parser = argparse.ArgumentParser(description="Run rumor spreading experiments.")
    parser.add_argument(
        "experiments",
        nargs="*",
        default=["all"],
        help="names from experiments.EXPERIMENTS, or all (default)",
    )
    # imported here so that `import rumor_spreading_models` stays light
    from rumor_spreading_models.experiments import run

    run(parser.parse_args().experiments)
