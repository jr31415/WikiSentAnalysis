import requests
from bs4 import BeautifulSoup
import random
import re
from pathlib import Path

def _get_random_articles(x):
    headers = {
    "User-Agent": "WikiSentAnalysis/1.0"
                  "(https://github.com/jr31415/WikiSentAnalysis)"
                  "python-requests"
    }
    articles = []
    texts = []

    for i in range(x):
        article = requests.get("https://en.wikipedia.org/wiki/Special:Random", headers = headers)
        articles.append(article)

    for article in articles:
        html = article.text
        soup = BeautifulSoup(html, "html.parser")
        for h2 in soup.find_all("h2"):
            h2.insert(0, "_____")

        p_list = soup.find_all(["p", "h2"])
        text = ""
        for p in p_list:
            text += p.get_text() + "\n"

        texts.append(text)
        

    return texts

def _get_sections(text):
    """Takes in a specially formatted txt file
    containing a wikipedia article, and returns
    the text from each section
    """
    sections = dict()
   
    sections_list = text.split("_____")

    topics = [section.split("\n")[0] for section in sections_list if section.split() != ""]

    for topic_id, topic in enumerate(topics):
        sections[topic] = sections_list[topic_id][len(topic):]
    
    if "External links" in sections.keys():
        del sections["External links"]
    
    return sections

def _cleanup_section(text):
    """Takes an unformatted section of text,
    and cleans it up, removing any bracketed numbers
    and newlines
    """
    chars = "/()\"'$*"
    text = re.sub(r"\[(.*?)\]", "", text)
    for char in chars:
        text = text.replace(char, "")
    text = text.replace("\n", " ")
    text = text.strip()
    return text

def main():
    random_articles = _get_random_articles(100)
    sentences = []
    outs = []

    for article in random_articles:
        sections = _get_sections(article)
        for section in sections.items():
            sentences.extend([sample for sample in _cleanup_section(section[1]).split(".") if sample.replace(" ", "") != ""])

    random.shuffle(sentences)
    running_total = 0

    for sentence in sentences:
        inp = input(f"{sentence}: 0 is negative, 1 is neutral, 2 is positive, 3 is skip\n")
        if inp == "3": 
            continue
        if inp not in ["0", "1", "2"]:
            break
        running_total += 1
        outs.append(f"{inp}: {sentence}")
        if running_total > 200:
            break

    Path("valid.txt").write_text("\n".join(outs))

if __name__ == "__main__":
    main()