import argparse  # разбор аргументов командной строки (url, лимит); можно заменить на sys.argv вручную
import os  # пути к папкам и файлам; стандартная библиотека, замена не нужна
import re  # поиск слов в тексте и сжатие пробелов; можно заменить на ручной разбор строк
from collections import deque  # очередь «кто следующий» для обхода ссылок; можно заменить на list, но deque быстрее с начала
from html.parser import HTMLParser  # разбор html без лишних зависимостей; можно заменить на beautifulsoup
from urllib.parse import urljoin, urlparse, unquote  # + unquote: кириллица в url вместо %D1%84...

import requests  # http-запросы к сайту; можно заменить на urllib.request, но requests проще


class LinkAndTextParser(HTMLParser):
    # зачем: вытащить из html обычный текст и список ссылок без сторонних библиотек.
    # что делает: наследует стандартный парсер и реагирует на теги и куски текста.
    # вызывается: не напрямую — создаётся в fetch(), дальше parser.feed() вызывает методы ниже.
    def __init__(self) -> None:
        # зачем: подготовить пустые списки и счётчик «внутри script/style».
        # что делает: вызывает конструктор базового класса и обнуляет поля.
        # вызывается: один раз при создании LinkAndTextParser() в fetch().
        super().__init__()  # инициализация базового парсера; обязательно для корректной работы
        self.links: list[str] = []  # сюда складываем href из тегов <a>
        self.text_parts: list[str] = []  # куски текста со страницы (потом склеим)
        self.skip_depth = 0  # глубина вложенности script/style — внутри них текст не берём

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # зачем: понять, открывается ли ссылка или «мусорный» блок.
        # что делает: при <a> сохраняет href; при script/style увеличивает глубину пропуска.
        # вызывается: автоматически из parser.feed() на каждый открывающий тег.
        if tag in {"script", "style"}:  # внутри скриптов и стилей не читаем «текст страницы»
            self.skip_depth += 1  # увеличиваем счётчик «мы внутри мусорного блока»
            return  # дальше для этого тега ничего не делаем
        if tag == "a":  # гиперссылка — из неё нужен адрес перехода
            href = dict(attrs).get("href")  # достаём атрибут href из списка пар (имя, значение)
            if href:  # пустые ссылки пропускаем
                self.links.append(href)  # сохраняем как есть (относительный или полный путь)

    def handle_endtag(self, tag: str) -> None:
        # зачем: закончить пропуск текста после script/style.
        # что делает: уменьшает skip_depth при закрывающем теге script или style.
        # вызывается: автоматически из parser.feed() на каждый закрывающий тег.
        if tag in {"script", "style"} and self.skip_depth:  # выходим из пропускаемого блока
            self.skip_depth -= 1  # уменьшаем глубину; когда 0 — снова читаем обычный текст

    def handle_data(self, data: str) -> None:
        # зачем: собрать видимый текст страницы по кускам.
        # что делает: если не внутри script/style, добавляет строку в text_parts.
        # вызывается: автоматически из parser.feed() на каждый фрагмент текста.
        if not self.skip_depth:  # только если не внутри script/style
            self.text_parts.append(data)  # добавляем видимый текст (пробелы потом нормализуем)


def normalize_url(url: str) -> str:
    # зачем: единый вид url + кириллица в пути/query вместо %D1%84... в index.txt.
    # что делает: urlparse, unquote(path/query), без #fragment.
    # вызывается: старт crawl, каждая ссылка из urljoin.
    p = urlparse(url.strip())
    return p._replace(fragment="", path=unquote(p.path or "/"), query=unquote(p.query)).geturl()


def extract_words(text: str) -> list[str]:
    # зачем: проверить, достаточно ли на странице «слов», чтобы сохранить её как документ.
    # что делает: находит подряд идущие буквы/цифры и возвращает список.
    # вызывается: в crawl() перед сохранением страницы (сравнение с min_words).
    return re.findall(r"[A-Za-zА-Яа-яЁё0-9]+", text)


def fetch(url: str, timeout: int) -> tuple[str, list[str]]:
    # зачем: получить содержимое одной страницы для обхода и фильтра.
    # что делает: http get, парсинг html в текст и список href.
    # вызывается: из crawl() для каждого url из очереди.
    response = requests.get(url, timeout=timeout, headers={"User-Agent": "SimpleCrawler/1.0"})  # get-запрос; user-agent часто требуют сайты
    response.raise_for_status()  # если 404/500 — исключение, страницу не считаем успешной
    if "text/html" not in response.headers.get("Content-Type", ""):  # не html (картинка, pdf) — пропускаем
        return "", []  # пустой текст и пустые ссылки
    parser = LinkAndTextParser()  # создаём парсер на эту страницу
    parser.feed(response.text)  # прогоняем сырой html через парсер
    text = re.sub(r"\s+", " ", " ".join(parser.text_parts)).strip()  # склеиваем куски и сжимаем пробелы в один
    return text, parser.links  # текст для сохранения и ссылки для дальнейшего обхода


def crawl(start_urls: list[str], limit: int, min_words: int, timeout: int, out_dir: str) -> int:
    # зачем: собрать корпус страниц с сайта и записать index.txt + файлы документов.
    # что делает: bfs по ссылкам в пределах хостов, сохраняет только длинные тексты.
    # вызывается: из main() после разбора аргументов командной строки.
    docs_dir = os.path.join(out_dir, "docs")  # подпапка для doc_0001.txt и т.д.
    os.makedirs(docs_dir, exist_ok=True)  # создать папку, если её ещё нет
    index_path = os.path.join(out_dir, "index.txt")  # файл соответствия номер — url

    queue = deque(normalize_url(url) for url in start_urls)  # очередь адресов для посещения
    allowed_hosts = {urlparse(url).netloc for url in queue}  # не уходим на чужие домены (только хосты стартов)
    visited: set[str] = set()  # уже открывали этот url — второй раз не качаем
    saved = 0  # сколько документов уже записали на диск

    with open(index_path, "w", encoding="utf-8") as index_file:  # индекс пишем по мере сохранения
        while queue and saved < limit:  # пока есть куда идти и не набрали лимит
            url = queue.popleft()  # берём следующий адрес из начала очереди (ширина в первую очередь)
            if url in visited:  # дубликат в очереди — пропускаем
                continue
            visited.add(url)  # помечаем адрес посещённым

            try:
                text, raw_links = fetch(url, timeout)  # качаем и парсим
            except requests.RequestException:  # сеть, таймаут, запрет — просто идём дальше
                continue

            if len(extract_words(text)) >= min_words:  # страница достаточно «толстая» по словам
                saved += 1  # новый номер документа
                doc_path = os.path.join(docs_dir, f"doc_{saved:04d}.txt")  # имя файла с ведущими нулями
                with open(doc_path, "w", encoding="utf-8") as doc_file:
                    doc_file.write(text + "\n")  # сохраняем сырой текст одной строкой файла (внутри — весь текст)
                index_file.write(f"{saved}\t{url}\n")  # номер и табуляция и url

            for raw_link in raw_links:  # все ссылки с этой страницы
                next_url = normalize_url(urljoin(url, raw_link))  # относительная ссылка превращается в полный url
                parsed = urlparse(next_url)  # разбираем, чтобы проверить схему и хост
                if parsed.scheme in {"http", "https"} and parsed.netloc in allowed_hosts and next_url not in visited:
                    queue.append(next_url)  # в очередь на будущее (ещё не visited — проверим при извлечении)

    return saved  # сколько файлов реально сохранили


def main() -> None:
    # зачем: точка входа программы и чтение параметров запуска.
    # что делает: настраивает argparse, вызывает crawl(), печатает итог.
    # вызывается: из блока if __name__ == "__main__" внизу файла.
    parser = argparse.ArgumentParser(description="Скачивание 100+ русскоязычных страниц в текстовые файлы")  # справка --help
    parser.add_argument("urls", nargs="+", help="несколько стартовых url")  # обязательные позиционные аргументы
    parser.add_argument("--limit", type=int, default=300, help="сколько документов сохранить")  # можно изменить число
    parser.add_argument("--min-words", type=int, default=1000, help="минимум слов в документе")  # порог «достаточно текста»
    parser.add_argument("--timeout", type=int, default=12, help="таймаут запроса в секундах")  # защита от зависания
    parser.add_argument("--out", default=os.path.join("task1", "data"), help="папка для index.txt и docs")  # куда писать
    args = parser.parse_args()  # разобранные значения из командной строки

    saved = crawl(args.urls, args.limit, args.min_words, args.timeout, args.out)  # запуск обхода
    print(f"сохранено документов: {saved}")  # краткий отчёт в консоль
    print(f"файлы: {os.path.abspath(args.out)}")  # полный путь к папке с результатом


if __name__ == "__main__":
    main()  # точка входа при запуске python task1/crawler.py
