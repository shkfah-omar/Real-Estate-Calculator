from django.core.management.base import BaseCommand

from apps.training.services import train_and_import


class Command(BaseCommand):
    help = "Train all models, persist the best, and import the run into the database."

    def add_arguments(self, parser):
        parser.add_argument(
            "--refresh",
            action="store_true",
            help="Re-download the dataset instead of using the local cache.",
        )

    def handle(self, *args, **options):
        self.stdout.write("Training models...")
        run = train_and_import(refresh=options["refresh"])

        self.stdout.write("")
        self.stdout.write(f"{'Model':<20}{'RMSE':>12}{'R2':>10}")
        self.stdout.write("-" * 42)
        for result in run.results.all():
            marker = "  <- best" if result.is_best else ""
            self.stdout.write(
                f"{result.name:<20}{result.rmse:>12,.0f}{result.r2:>10.4f}{marker}"
            )

        self.stdout.write("")
        self.stdout.write(
            self.style.SUCCESS(
                f"Imported training run #{run.pk}: best model = {run.best_model}"
            )
        )
