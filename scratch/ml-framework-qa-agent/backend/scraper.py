"""Web scraping utilities for documentation and GitHub repos."""

import logging
import re
from typing import List, Dict, Optional
from pathlib import Path
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
import time

logger = logging.getLogger(__name__)


class DocumentationScraper:
    """Scrapes documentation from official framework websites."""
    
    def __init__(self, base_url: str):
        """
        Initialize scraper with base URL.
        
        Args:
            base_url: Base URL of the documentation site
        """
        self.base_url = base_url
        self.visited_urls = set()
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (compatible; MLFrameworkAgent/1.0)'
        })
    
    def scrape_page(self, url: str) -> Optional[Dict]:
        """
        Scrape a single documentation page.
        
        Args:
            url: URL of the page to scrape
        
        Returns:
            Dictionary with page content and metadata
        """
        try:
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'lxml')
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            # Extract main content
            main_content = soup.find('main') or soup.find('article') or soup.find('body')
            
            if not main_content:
                return None
            
            # Get text content
            text = main_content.get_text(separator='\n', strip=True)
            
            # Clean up extra whitespace
            text = re.sub(r'\n\s*\n', '\n\n', text)
            
            # Extract title
            title = soup.find('h1')
            title_text = title.get_text(strip=True) if title else url
            
            return {
                'url': url,
                'title': title_text,
                'content': text,
                'type': 'documentation'
            }
        except Exception as e:
            logger.error(f"Error scraping {url}: {e}")
            return None
    
    def scrape_multiple(self, urls: List[str], delay: float = 1.0) -> List[Dict]:
        """
        Scrape multiple pages with rate limiting.
        
        Args:
            urls: List of URLs to scrape
            delay: Delay between requests in seconds
        
        Returns:
            List of scraped page dictionaries
        """
        results = []
        for url in urls:
            if url in self.visited_urls:
                continue
            
            logger.info(f"Scraping: {url}")
            page_data = self.scrape_page(url)
            
            if page_data:
                results.append(page_data)
                self.visited_urls.add(url)
            
            time.sleep(delay)
        
        return results


class GitHubRepoScraper:
    """Scrapes README and documentation from GitHub repositories."""
    
    def __init__(self):
        """Initialize GitHub scraper."""
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (compatible; MLFrameworkAgent/1.0)',
            'Accept': 'application/vnd.github.v3+json'
        })
    
    def get_readme(self, repo_url: str) -> Optional[Dict]:
        """
        Fetch README from a GitHub repository.
        
        Args:
            repo_url: GitHub repository URL
        
        Returns:
            Dictionary with README content and metadata
        """
        try:
            # Extract owner and repo from URL
            parts = urlparse(repo_url).path.strip('/').split('/')
            if len(parts) < 2:
                return None
            
            owner, repo = parts[0], parts[1]
            
            # Try to get README via GitHub API
            api_url = f"https://api.github.com/repos/{owner}/{repo}/readme"
            response = self.session.get(api_url, timeout=10)
            
            if response.status_code == 200:
                data = response.json()
                # Get raw content
                raw_url = data.get('download_url')
                if raw_url:
                    content_response = self.session.get(raw_url, timeout=10)
                    content = content_response.text
                    
                    return {
                        'url': repo_url,
                        'title': f"{owner}/{repo} README",
                        'content': content,
                        'type': 'github_readme'
                    }
            
            # Fallback: try to scrape README from web
            readme_url = f"{repo_url}/blob/main/README.md"
            response = self.session.get(readme_url, timeout=10)
            
            if response.status_code == 200:
                soup = BeautifulSoup(response.content, 'lxml')
                article = soup.find('article')
                
                if article:
                    content = article.get_text(separator='\n', strip=True)
                    return {
                        'url': repo_url,
                        'title': f"{owner}/{repo} README",
                        'content': content,
                        'type': 'github_readme'
                    }
            
            return None
        except Exception as e:
            logger.error(f"Error fetching README from {repo_url}: {e}")
            return None
    
    def scrape_repos(self, repos: List[Dict], delay: float = 1.0) -> List[Dict]:
        """
        Scrape multiple GitHub repositories.
        
        Args:
            repos: List of repository info dictionaries
            delay: Delay between requests in seconds
        
        Returns:
            List of scraped content dictionaries
        """
        results = []
        for repo_info in repos:
            repo_url = repo_info.get('url')
            if not repo_url:
                continue
            
            logger.info(f"Scraping GitHub repo: {repo_url}")
            readme_data = self.get_readme(repo_url)
            
            if readme_data:
                # Add repo metadata
                readme_data['stars'] = repo_info.get('stars', 0)
                readme_data['description'] = repo_info.get('description', '')
                results.append(readme_data)
            
            time.sleep(delay)
        
        return results
