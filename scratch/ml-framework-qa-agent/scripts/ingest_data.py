#!/usr/bin/env python3
"""
Data ingestion script for ML Framework Q&A Agent.

This script scrapes documentation and GitHub repositories for PyTorch, NumPy, SciPy, and JAX,
then processes and stores them in the vector database.
"""

import sys
try:
    __import__('pysqlite3')
    sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
except ImportError:
    pass

import argparse
import logging
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from backend.data_sources import get_all_sources, DOCUMENTATION_SOURCES, GITHUB_REPOS
from backend.scraper import DocumentationScraper, GitHubRepoScraper
from backend.document_processor import document_processor
from backend.vector_store import vector_store
from config import settings

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def ingest_framework_data(framework: str, sample_mode: bool = False):
    """
    Ingest data for a specific framework.
    
    Args:
        framework: Framework name (pytorch, numpy, scipy, jax)
        sample_mode: If True, only scrape first doc page and README
    """
    logger.info(f"Starting ingestion for {framework}")
    
    # Get documentation sources
    doc_urls = DOCUMENTATION_SOURCES.get(framework, [])
    if sample_mode and doc_urls:
        doc_urls = doc_urls[:1]  # Only first URL in sample mode
    
    # Scrape documentation
    scraped_docs = []
    if doc_urls:
        logger.info(f"Scraping {len(doc_urls)} documentation page(s) for {framework}")
        doc_scraper = DocumentationScraper(base_url=doc_urls[0])
        scraped_docs = doc_scraper.scrape_multiple(doc_urls, delay=0.5)
        logger.info(f"Scraped {len(scraped_docs)} documentation pages")
    
    # Get GitHub repos
    repos = GITHUB_REPOS.get(framework, [])
    if sample_mode and repos:
        repos = repos[:1]  # Only first repo in sample mode
    
    # Scrape GitHub repos
    scraped_repos = []
    if repos:
        logger.info(f"Scraping {len(repos)} GitHub repo(s) for {framework}")
        github_scraper = GitHubRepoScraper()
        scraped_repos = github_scraper.scrape_repos(repos, delay=0.5)
        logger.info(f"Scraped {len(scraped_repos)} GitHub READMEs")
    
    # Combine all documents
    all_documents = scraped_docs + scraped_repos
    
    if not all_documents:
        logger.warning(f"No documents scraped for {framework}")
        return 0
    
    # Process documents
    logger.info(f"Processing {len(all_documents)} documents for {framework}")
    contents, metadatas, ids = document_processor.process_documents(
        all_documents,
        framework
    )
    
    # Add to vector store
    if contents:
        logger.info(f"Adding {len(contents)} chunks to vector store")
        vector_store.add_documents(contents, metadatas, ids)
        logger.info(f"Successfully ingested {len(contents)} chunks for {framework}")
        return len(contents)
    
    return 0


def main():
    """Main ingestion function."""
    parser = argparse.ArgumentParser(
        description="Ingest documentation and GitHub data for ML frameworks"
    )
    parser.add_argument(
        "--frameworks",
        nargs="+",
        choices=["pytorch", "numpy", "scipy", "jax", "all"],
        default=["all"],
        help="Frameworks to ingest (default: all)"
    )
    parser.add_argument(
        "--sample-mode",
        action="store_true",
        help="Sample mode: only scrape first doc and README for quick testing"
    )
    parser.add_argument(
        "--clear",
        action="store_true",
        help="Clear existing vector store before ingestion"
    )
    
    args = parser.parse_args()
    
    # Clear vector store if requested
    if args.clear:
        logger.info("Clearing existing vector store...")
        vector_store.clear()
    
    # Determine which frameworks to ingest
    if "all" in args.frameworks:
        frameworks = ["pytorch", "numpy", "scipy", "jax"]
    else:
        frameworks = args.frameworks
    
    logger.info(f"Starting data ingestion for frameworks: {', '.join(frameworks)}")
    if args.sample_mode:
        logger.info("Running in SAMPLE MODE - limited data ingestion")
    
    # Ingest data for each framework
    total_chunks = 0
    for framework in frameworks:
        try:
            chunks = ingest_framework_data(framework, args.sample_mode)
            total_chunks += chunks
        except Exception as e:
            logger.error(f"Error ingesting {framework}: {e}", exc_info=True)
    
    # Final summary
    logger.info("=" * 60)
    logger.info(f"Ingestion complete!")
    logger.info(f"Total chunks added: {total_chunks}")
    logger.info(f"Total documents in vector store: {vector_store.get_count()}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
