from playwright.sync_api import sync_playwright
from bs4 import BeautifulSoup
import time
import random
import pandas as pd
import re


class OtomotoScraper:
    def __init__(self, base_url="https://www.otomoto.pl/osobowe", max_pages=5):
        self.base_url = base_url
        self.max_pages = max_pages
        self.cars_data = []

    def _setup_browser(self, p):
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            viewport={'width': 1920, 'height': 1080}
        )
        return browser, context.new_page()

    def _scroll_page(self, page):
        try:
            page.wait_for_selector('article', timeout=10000)
            for _ in range(8):
                page.mouse.wheel(0, 1200)
                time.sleep(random.uniform(0.5, 1.2))
        except Exception as e:
            print(f"Błąd podczas scrollowania: {e}")

    def _extract_number(self, text):
        if not text:
            return None
        clean_text = text.replace(' ', '').replace('\xa0', '')
        match = re.search(r'\d+', clean_text)
        return int(match.group()) if match else None

    def _parse_listing(self, article):
        car_info = {}

        link_tag = article.find('a')
        car_info['URL'] = link_tag['href'] if link_tag and 'href' in link_tag.attrs else None

        title_tag = article.find(['h1', 'h2', 'h6'])
        full_title = title_tag.text.strip() if title_tag else ""

        if full_title:
            parts = full_title.split(' ', 1)
            car_info['Brand'] = parts[0]
            car_info['Model'] = parts[1] if len(parts) > 1 else "Brak"
        else:
            car_info['Brand'] = "Brak"
            car_info['Model'] = "Brak"

        car_info['Selling_Price'] = None
        currency_p = article.find(string=re.compile(r'PLN|EUR'))

        if currency_p:
            parent_tag = currency_p.parent
            price_h3 = parent_tag.find_previous_sibling('h3')
            if price_h3:
                car_info['Selling_Price'] = self._extract_number(price_h3.text)

        if not car_info['Selling_Price']:
            for h3 in article.find_all('h3'):
                num = self._extract_number(h3.text)
                if num and num > 500:
                    car_info['Selling_Price'] = num
                    break

        car_info['Year'] = None
        car_info['KM_Driven'] = None
        car_info['Fuel'] = None
        car_info['Transmission'] = None

        details = article.find_all(['li', 'dd', 'p', 'span'])

        for detail in details:
            original_text = detail.text.strip()
            text_lower = original_text.lower()

            if 'km' in original_text and not car_info['KM_Driven']:
                match = re.search(r'([\d\s\xa0]+)\s*km\b', original_text)
                if match:
                    car_info['KM_Driven'] = self._extract_number(match.group(1))
            elif 'manualna' in text_lower or 'automatyczna' in text_lower:
                car_info['Transmission'] = original_text.capitalize()
            elif any(fuel in text_lower for fuel in ['benzyna', 'diesel', 'hybryda', 'elektryczny']):
                car_info['Fuel'] = original_text.capitalize()
            elif re.match(r'^(19|20)\d{2}$', text_lower) and not car_info['Year']:
                car_info['Year'] = int(text_lower)

        return car_info

    def scrape(self):
        print(f"Rozpoczynam scraping Otomoto (Stron: {self.max_pages})...")

        with sync_playwright() as p:
            browser, page = self._setup_browser(p)

            for current_page in range(1, self.max_pages + 1):
                url = f"{self.base_url}?page={current_page}"
                print(f"Pobieram stronę {current_page}/{self.max_pages}: {url}")

                try:
                    page.goto(url)
                    self._scroll_page(page)

                    html = page.content()
                    soup = BeautifulSoup(html, 'lxml')
                    listings = soup.find_all('article')

                    print(f"   Znaleziono {len(listings)} ogłoszeń. Przetwarzam...")

                    for article in listings:
                        car_data = self._parse_listing(article)
                        if car_data and car_data.get('Selling_Price'):
                            self.cars_data.append(car_data)

                except Exception as e:
                    print(f"Błąd {current_page}: {e}")

                time.sleep(random.uniform(3.0, 6.0))

            browser.close()

    def save_to_csv(self, filename="../../data/raw/otomoto_cars.csv"):
        if not self.cars_data:
            print("Brak danych do zapisania.")
            return

        df = pd.DataFrame(self.cars_data)

        df = df.dropna(subset=['URL'])
        df = df.drop_duplicates(subset=['URL'])

        df = df.drop(columns=['URL'])

        df = df.dropna()
        df = df[(df['Brand'] != 'Brak') & (df['Model'] != 'Brak')]

        df.to_csv(filename, index=False, encoding='utf-8')
        print(f"Zapisano {len(df)} aut")


if __name__ == "__main__":
    scraper = OtomotoScraper(max_pages=100)
    scraper.scrape()
    scraper.save_to_csv()