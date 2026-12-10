import argparse

from src.scripts.experiments import fixed_experiment, save_plot, slow_experiment, sudden_experiment


def main():
    parser = argparse.ArgumentParser(description="Молекулярное моделирование газа, М7 и М7А")
    parser.add_argument("scenario", choices=("fixed", "slow", "sudden"))
    parser.add_argument("--seed", type=int, default=7, help="начальное состояние генератора")
    parser.add_argument("--output", help="путь для сохранения графика, например plots/fixed.png")
    parser.add_argument("--animate", action="store_true", help="показать анимацию движения газа")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed должен быть неотрицательным")

    if not args.animate:
        import matplotlib

        matplotlib.use("Agg")

    from src.graphics.plotting import plot_quasistatic, plot_stationary, plot_sudden

    if args.scenario == "fixed":
        results = fixed_experiment(args.seed, args.animate)
        run = results[0]
        if args.output:
            save_plot(plot_stationary(results), args.output)
    elif args.scenario == "slow":
        results = slow_experiment(args.seed, args.animate)
        run = results[0]
        if args.output:
            save_plot(plot_quasistatic(results), args.output)
    else:
        run, sound = sudden_experiment(args.seed, args.animate)
        if args.output:
            save_plot(plot_sudden(run, sound), args.output)

    if args.animate:
        import matplotlib.pyplot as plt

        from src.graphics.visualization import animate_gas

        animation = animate_gas(run["vessel"], run["frames"])
        plt.show()
        return animation


if __name__ == "__main__":
    main()
