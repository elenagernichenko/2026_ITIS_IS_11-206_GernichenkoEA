import argparse
import os
import re
from collections import deque
from html.parser import HTMLParser
from urllib.parse import urljoin, urlparse

import requests


class LinkAndTextParser(HTMLParser):
    # собираем ссылки и чистый текст со страницы
    def __init__(self) -> None:
        super().__init__()
        self.links: list[str] = []
        self.text_parts: list[str] = []
        self.skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style"}:
            self.skip_depth += 1
            return
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style"} and self.skip_depth:
            self.skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self.skip_depth:
            self.text_parts.append(data)


def normalize_url(url: str) -> str:
    # приводим url к стабильному виду
    parsed = urlparse(url.strip())
    path = parsed.path or "/"
    return parsed._replace(fragment="", path=path).geturl()


def extract_words(text: str) -> list[str]:
    # считаем слова для фильтра в 1000+ слов
    return re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", text)


def fetch(url: str, timeout: int) -> tuple[str, list[str]]:
    # скачиваем страницу и выделяем текст с ссылками
    response = requests.get(url, timeout=timeout, headers={"User-Agent": "SimpleCrawler/1.0"})
    response.raise_for_status()
    if "text/html" not in response.headers.get("Content-Type", ""):
        return "", []
    parser = LinkAndTextParser()
    parser.feed(response.text)
    text = re.sub(r"\s+", " ", " ".join(parser.text_parts)).strip()
    return text, parser.links


def crawl(start_urls: list[str], limit: int, min_words: int, timeout: int, out_dir: str) -> int:
    # настраиваем каталог вывода
    docs_dir = os.path.join(out_dir, "docs")
    os.makedirs(docs_dir, exist_ok=True)
    index_path = os.path.join(out_dir, "index.txt")

    # готовим очередь обхода от нескольких стартовых url
    queue = deque(normalize_url(url) for url in start_urls)
    allowed_hosts = {urlparse(url).netloc for url in queue}
    visited: set[str] = set()
    saved = 0

    # обходим страницы в ширину до нужного лимита
    with open(index_path, "w", encoding="utf-8") as index_file:
        while queue and saved < limit:
            url = queue.popleft()
            if url in visited:
                continue
            visited.add(url)

            try:
                text, raw_links = fetch(url, timeout)
            except requests.RequestException:
                continue

            # сохраняем только достаточно длинные тексты
            if len(extract_words(text)) >= min_words:
                saved += 1
                doc_path = os.path.join(docs_dir, f"doc_{saved:04d}.txt")
                with open(doc_path, "w", encoding="utf-8") as doc_file:
                    doc_file.write(text + "\n")
                index_file.write(f"{saved}\t{url}\n")

            # добавляем дочерние ссылки с допустимых хостов
            for raw_link in raw_links:
                next_url = normalize_url(urljoin(url, raw_link))
                parsed = urlparse(next_url)
                if parsed.scheme in {"http", "https"} and parsed.netloc in allowed_hosts and next_url not in visited:
                    queue.append(next_url)

    return saved


def main() -> None:
    # читаем аргументы командной строки
    parser = argparse.ArgumentParser(description="Скачивание 100+ русскоязычных страниц в текстовые файлы")
    parser.add_argument("urls", nargs="+", help="несколько стартовых url")
    parser.add_argument("--limit", type=int, default=300, help="сколько документов сохранить")
    parser.add_argument("--min-words", type=int, default=1000, help="минимум слов в документе")
    parser.add_argument("--timeout", type=int, default=12, help="таймаут запроса в секундах")
    parser.add_argument("--out", default=os.path.join("task1", "data"), help="папка для index.txt и docs")
    args = parser.parse_args()

    # запускаем краулер и печатаем результат
    saved = crawl(args.urls, args.limit, args.min_words, args.timeout, args.out)
    print(f"сохранено документов: {saved}")
    print(f"файлы: {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
