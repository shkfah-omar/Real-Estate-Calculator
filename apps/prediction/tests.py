from django.test import TestCase
from django.urls import reverse


class ProjectSmokeTests(TestCase):
    """Sanity checks that the project is wired up correctly."""

    def test_openapi_schema_is_served(self):
        response = self.client.get(reverse("schema"))
        self.assertEqual(response.status_code, 200)

    def test_swagger_docs_page_loads(self):
        response = self.client.get(reverse("swagger-ui"))
        self.assertEqual(response.status_code, 200)
