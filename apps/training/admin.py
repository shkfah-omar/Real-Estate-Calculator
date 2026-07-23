from django.contrib import admin

from .models import ModelResult, TrainingRun


class ModelResultInline(admin.TabularInline):
    model = ModelResult
    extra = 0
    readonly_fields = ["name", "mae", "mse", "rmse", "r2", "training_time", "is_best"]
    can_delete = False


@admin.register(TrainingRun)
class TrainingRunAdmin(admin.ModelAdmin):
    list_display = ["id", "best_model", "trained_at", "n_rows", "created_at"]
    readonly_fields = ["created_at"]
    inlines = [ModelResultInline]


@admin.register(ModelResult)
class ModelResultAdmin(admin.ModelAdmin):
    list_display = ["name", "run", "rmse", "r2", "is_best"]
    list_filter = ["name", "is_best"]
