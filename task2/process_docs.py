import argparse
import os
import re

from pymorphy3 import MorphAnalyzer


# задаем минимальный набор русских стоп-слов
STOP_WORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то", "все", "она",
    "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за", "бы", "по", "только", "ее",
    "мне", "было", "вот", "от", "меня", "еще", "нет", "о", "из", "ему", "теперь", "когда",
    "даже", "ну", "вдруг", "ли", "если", "уже", "или", "ни", "быть", "был", "него", "до",
    "вас", "нибудь", "опять", "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей",
    "может", "они", "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя", "их", "чем",
    "была", "сам", "чтоб", "без", "будто", "человек", "чего", "раз", "тоже", "себе", "под",
    "будет", "ж", "тогда", "кто", "этот", "того", "потому", "этого", "какой", "совсем",
    "ним", "здесь", "этом", "один", "почти", "мой", "тем", "чтобы", "нее", "сейчас", "были",
    "куда", "зачем", "всех", "никогда", "можно", "при", "наконец", "два", "об", "другой",
    "хоть", "после", "над", "больше", "тот", "через", "эти", "нас", "про", "всего", "них",
    "какая", "много", "разве", "три", "эту", "моя", "впрочем", "хорошо", "свою", "этой",
    "перед", "иногда", "лучше", "чуть", "том", "нельзя", "такой", "им", "более", "всегда",
    "конечно", "всю", "между",
}


def process_text(text: str, morph: MorphAnalyzer, cache: dict[str, str]) -> str:
    # выделяем русские слова и приводим к нижнему регистру
    tokens = re.findall(r"[а-яё]+", text.lower())
    # лемматизируем и отбрасываем стоп-слова
    lemmas = [cache.setdefault(token, morph.parse(token)[0].normal_form) for token in tokens if token not in STOP_WORDS]
    return " ".join(lemma for lemma in lemmas if lemma not in STOP_WORDS)


def run(input_dir: str, output_dir: str) -> int:
    # создаем каталог для обработанных файлов
    os.makedirs(output_dir, exist_ok=True)
    morph = MorphAnalyzer()
    cache: dict[str, str] = {}
    saved = 0
    # обрабатываем все txt-файлы из входной папки
    for name in sorted(os.listdir(input_dir)):
        if not name.endswith(".txt"):
            continue
        in_path = os.path.join(input_dir, name)
        out_path = os.path.join(output_dir, name)
        with open(in_path, "r", encoding="utf-8") as f:
            text = f.read()
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(process_text(text, morph, cache) + "\n")
        saved += 1
    return saved


def main() -> None:
    # читаем аргументы командной строки
    parser = argparse.ArgumentParser(description="токенизация, лемматизация и удаление стоп-слов")
    parser.add_argument("--input", default=os.path.join("task1", "data", "docs"), help="папка с исходными txt")
    parser.add_argument("--output", default=os.path.join("task2", "data", "docs_processed"), help="папка для результата")
    args = parser.parse_args()
    # запускаем обработку и печатаем итог
    count = run(args.input, args.output)
    print(f"обработано документов: {count}")
    print(f"файлы: {os.path.abspath(args.output)}")


if __name__ == "__main__":
    main()
