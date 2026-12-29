import os
import re
import sys
import time
import logging

import pandas as pd
import requests
import urllib3
from bs4 import BeautifulSoup

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from import_utils import ensure_datasets_dir, save_dataset

from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
from offline_io import track_run, record_series  # noqa: E402
OFFLINE_ENABLED = True

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ParaguayCattlePricesValorCarneExtractor:
    """
    Weekly Mercosur steer (novillo) prices for Paraguay from Valor Carne's
    'Novillo Mercosur' column, fetched via the site's WordPress REST API.
    Each post contains a 4-country (AR/BR/PY/UY) table in USD/kg carcass.
    """

    REST_URL = 'https://www.valorcarne.com.ar/wp-json/wp/v2/posts'
    PRICE_RE = re.compile(r'(\d+[,.]\d{1,2})')
    TITLE_RE = re.compile(r'novillo\s+mercosur', re.I)

    def __init__(self, per_page: int = 100, sleep_sec: float = 0.3):
        self.filename = 'PY_CATTLE_PRICES_VALORCARNE.csv'
        self.per_page = per_page
        self.sleep_sec = sleep_sec
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 '
                          '(KHTML, like Gecko) Version/17.4 Safari/605.1.15',
            'Accept': 'application/json',
            'Accept-Language': 'es-AR,es;q=0.9,en;q=0.8',
        })

    def _fetch_posts(self) -> list[dict]:
        posts: list[dict] = []
        page = 1
        while True:
            params = {'search': 'novillo mercosur', 'per_page': self.per_page, 'page': page}
            try:
                r = self.session.get(self.REST_URL, params=params, verify=True, timeout=30)
            except Exception as exc:
                logger.warning(f'page {page} error: {exc}')
                break
            if r.status_code == 400 and page > 1:
                break
            if r.status_code != 200:
                logger.warning(f'page {page} status {r.status_code}')
                break
            batch = r.json()
            if not batch:
                break
            posts.extend(batch)
            total_pages = int(r.headers.get('X-WP-TotalPages', '1'))
            logger.info(f'page {page}/{total_pages}: +{len(batch)} posts (total {len(posts)})')
            if page >= total_pages:
                break
            page += 1
            time.sleep(self.sleep_sec)
        return posts

    def _extract_paraguay_price(self, content_html: str) -> float | None:
        soup = BeautifulSoup(content_html, 'html.parser')
        for tr in soup.find_all('tr'):
            cells = [c.get_text(' ', strip=True) for c in tr.find_all(['td', 'th'])]
            row_text = ' '.join(cells)
            if re.search(r'paraguay', row_text, re.I):
                for cell in cells[1:]:
                    m = self.PRICE_RE.search(cell)
                    if m:
                        val = float(m.group(1).replace(',', '.'))
                        if 0.5 < val < 15:
                            return val

        plain = soup.get_text(' ', strip=True)
        m = re.search(r'Paraguay[^0-9]{0,60}(\d+[,.]\d{1,2})', plain, re.I)
        if m:
            val = float(m.group(1).replace(',', '.'))
            if 0.5 < val < 15:
                return val
        return None

    def extract(self) -> pd.DataFrame:
        posts = self._fetch_posts()
        logger.info(f'Fetched {len(posts)} posts matching "novillo mercosur"')

        rows = []
        for p in posts:
            title = BeautifulSoup(p.get('title', {}).get('rendered', ''), 'html.parser').get_text()
            if not self.TITLE_RE.search(title):
                continue
            content_html = p.get('content', {}).get('rendered', '')
            if not content_html:
                continue
            price = self._extract_paraguay_price(content_html)
            if price is None:
                continue
            try:
                date = pd.to_datetime(p['date']).tz_localize(None).normalize()
            except Exception:
                continue
            rows.append({
                'Date': date,
                'Paraguay_Novillo_USD_kg_Carcass': price,
                'Title': title,
                'Source_URL': p.get('link'),
            })

        if not rows:
            logger.error('No price rows extracted')
            return pd.DataFrame()

        df = pd.DataFrame(rows).drop_duplicates(subset=['Date']).sort_values('Date').reset_index(drop=True)
        datasets_dir = ensure_datasets_dir()
        save_dataset(df, datasets_dir / self.filename, index=False)
        logger.info(f'Saved {len(df)} weekly rows. Range: {df.Date.min().date()} to {df.Date.max().date()}')
        return df


def run():
    with track_run("py_cattle_prices_valorcarne") as stats:
        df = ParaguayCattlePricesValorCarneExtractor().extract()
        if df is None or df.empty:
            return df
        long = df.copy()
        long["date"] = pd.to_datetime(long["Date"]).dt.date
        long["value"] = pd.to_numeric(long["Paraguay_Novillo_USD_kg_Carcass"], errors="coerce")
        long = long.dropna(subset=["value"])[["date", "value"]]
        if not long.empty:
            result = record_series(long, series_id="PY_CATTLE_PRICES_VALORCARNE", run_id=stats["run_id"])
            stats["rows_written"] += result.rows_written
            stats["rows_added"] += result.rows_added
            stats["rows_revised"] += result.rows_revised
        return df


def main():
    run()


if __name__ == '__main__':
    main()
