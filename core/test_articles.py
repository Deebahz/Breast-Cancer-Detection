from django.test import TestCase, Client
from django.contrib.auth.models import User
from django.urls import reverse
from .models import Article


class ArticleModelTest(TestCase):
    """Test the Article model."""

    def setUp(self):
        self.article = Article.objects.create(
            title="Test Article",
            content="This is test content.",
            is_published=True
        )

    def test_article_creation(self):
        """Test that an article is created correctly."""
        self.assertEqual(self.article.title, "Test Article")
        self.assertTrue(self.article.is_published)

    def test_slug_auto_generation(self):
        """Test that slug is auto-generated from title."""
        self.assertEqual(self.article.slug, "test-article")

    def test_slug_uniqueness(self):
        """Test that duplicate slugs are handled."""
        article2 = Article.objects.create(
            title="Test Article",
            content="Another test content.",
            is_published=True
        )
        self.assertNotEqual(self.article.slug, article2.slug)
        self.assertTrue(article2.slug.startswith("test-article"))


class ArticleListViewTest(TestCase):
    """Test the article list view."""

    def setUp(self):
        self.client = Client()
        self.article1 = Article.objects.create(
            title="First Article",
            content="Content one",
            is_published=True
        )
        self.article2 = Article.objects.create(
            title="Second Article",
            content="Content two",
            is_published=True
        )
        self.article_unpublished = Article.objects.create(
            title="Unpublished Article",
            content="This should not appear",
            is_published=False
        )

    def test_article_list_page_loads(self):
        """Test that article list page loads successfully."""
        response = self.client.get(reverse('information'))
        self.assertEqual(response.status_code, 200)

    def test_published_articles_visible(self):
        """Test that only published articles are visible."""
        response = self.client.get(reverse('information'))
        self.assertContains(response, "First Article")
        self.assertContains(response, "Second Article")
        self.assertNotContains(response, "Unpublished Article")

    def test_search_functionality(self):
        """Test article search."""
        response = self.client.get(reverse('information'), {'q': 'First'})
        self.assertContains(response, "First Article")
        self.assertNotContains(response, "Second Article")

    def test_pagination(self):
        """Test that pagination works with multiple articles."""
        # Create 15 articles (10 per page)
        for i in range(13):  # 13 + 2 existing = 15
            Article.objects.create(
                title=f"Article {i+3}",
                content=f"Content {i}",
                is_published=True
            )
        response = self.client.get(reverse('information'))
        # Check pagination context
        self.assertTrue('paginator' in response.context)


class ArticleDetailViewTest(TestCase):
    """Test the article detail view."""

    def setUp(self):
        self.client = Client()
        self.article = Article.objects.create(
            title="Detail Test Article",
            content="<h1>Detailed Content</h1><p>Full article text.</p>",
            is_published=True
        )
        self.article_unpublished = Article.objects.create(
            title="Unpublished Detail",
            content="Should not be accessible",
            is_published=False
        )

    def test_article_detail_page_loads(self):
        """Test that article detail page loads successfully."""
        response = self.client.get(
            reverse('information_detail', kwargs={'slug': self.article.slug})
        )
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, self.article.title)
        self.assertContains(response, "Full article text")

    def test_unpublished_article_not_accessible(self):
        """Test that unpublished articles return 404."""
        response = self.client.get(
            reverse('information_detail', kwargs={'slug': self.article_unpublished.slug})
        )
        self.assertEqual(response.status_code, 404)

    def test_article_content_rendered_as_html(self):
        """Test that HTML content is rendered safely."""
        response = self.client.get(
            reverse('information_detail', kwargs={'slug': self.article.slug})
        )
        # Check that HTML tags are rendered
        self.assertContains(response, "<h1>", html=False)
        self.assertContains(response, "Full article text")

    def test_admin_edit_link_for_staff(self):
        """Test that edit link is shown for staff users."""
        staff_user = User.objects.create_user(
            username='staff_user',
            password='test_password',
            is_staff=True
        )
        self.client.login(username='staff_user', password='test_password')
        response = self.client.get(
            reverse('information_detail', kwargs={'slug': self.article.slug})
        )
        self.assertContains(response, "Edit in admin")
