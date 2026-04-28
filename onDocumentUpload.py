
import re, json
from collections import Counter
from pathlib import Path

from extractPages import extract_pages

from transformers import pipeline, AutoTokenizer
from textstat import gunning_fog
from datetime import datetime

_DIR = Path(__file__).parent

DOCUMENT_ID = '6143b7ac-63a8-44c3-894a-b13225726009'

PDFPAGE_SUST_START = 12
PDFPAGE_SUST_END = 25


# ----- Create sentences --------------------------------------------------------------------------

def split_text_to_sentences(text: str) -> list[str]:
    """Split plain text into sentences."""
    # Split on . ! ? followed by whitespace and an uppercase letter,
    # or end of string — avoids splitting on abbreviations/decimals
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [s.strip() for s in parts if s.strip() and len(s.split()) > 3]


def create_sentences(document_id: str) -> list:
    sentences = []
    for p_no, page in enumerate(extract_pages(document_id)):
        sentences.extend([(p_no + 1, s_no, s) for s_no, s in enumerate(split_text_to_sentences(page['content']))])
    return sentences


# ----- Classify with BERT ------------------------------------------------------------------------

def decide_label(e_bert, s_bert):
    """
    e_bert: {'label': 'e1_climate', 'score': 0.91}
    s_bert: {'label': 's1_ownworkforce', 'score': 0.99}
    Returns the winning label string, or 'other'.
    """
    THRESHOLD = 0.75

    e_label = e_bert['label'] if e_bert['score'] >= THRESHOLD else 'other'
    s_label = s_bert['label'] if s_bert['score'] >= THRESHOLD else 'other'

    # Both below threshold
    if e_label == 'other' and s_label == 'other':
        return 'other'

    # Only one passes threshold
    if e_label == 'other':
        return s_label
    if s_label == 'other':
        return e_label

    # Both pass threshold — pick the higher score
    return e_label if e_bert['score'] >= s_bert['score'] else s_label


def create_labels(sentences):
    """Creates the labels by deciding between the two outputs"""
    classification = {}
    
    # Apply both models to each sentence
    texts = [s[2] for s in sentences]
    for modeltype in ['e', 's']:
        model = f"victor-234/dhmsw-{modeltype}-bert"

        tokenizer = AutoTokenizer.from_pretrained(model)
        pipe = pipeline(model=model, tokenizer=tokenizer, truncation=True, batch_size=10)

        results = []
        for out in pipe(texts):
            results.append(out)

        classification[f'{modeltype}_bert'] = results

    # Pick the correct label and return the labels
    labels = []
    for e_bert, s_bert in zip(classification['e_bert'], classification['s_bert']):
        labels.append(decide_label(e_bert, s_bert))

    return labels


# ----- Create characteristics --------------------------------------------------------------------

def load_lm2011():
    """Loads the Loughran and McDonald dictionary from the precompiled JSON file"""
    with open(_DIR / "lm2011_sentiment_re.json") as f:
        data = json.load(f)

    flags = re.IGNORECASE | re.UNICODE
    return {
        key: re.compile(pattern, flags) 
        for key, pattern in data["patterns"].items()
    }


def count_lm2011_matches(compiled: dict, sentence: str) -> dict:
    """Count matches against the LM categories"""
    return {
        category: len(pattern.findall(sentence.lower()))
        for category, pattern in compiled.items()
    }


def find_numbers(text):
    """Simplified and lightweight function to find numbers in a text"""
    UNITS = r'(?:\s?(?:mt|kg|t|bn|mn|k|m|b|MW|GW|MWh|GWh|tCO2|CO2eq|tCO2eq|USD|EUR|€|\%))'
    NUMBER = (
        r'(?:\$|€)?'
        r'(?:\d{1,3}(?:[,\']\d{3})+|\d+)'     # thousands-formatted OR plain integer
        r'(?:[.,]\d+)?'                       # optional decimal
        r'(?:e[+-]?\d+)?'                     # optional scientific notation
        r'(?:' + UNITS + r')?'
    )

    return len(re.findall(NUMBER, text, re.IGNORECASE))


def create_textual_characteristics(lm2011_compiled, sentences):
    """Creates all textual characteristics from the texts of the sentences"""
    texts = [s[2] for s in sentences]

    characteristics = []
    for s in texts:
        lm2011 = count_lm2011_matches(lm2011_compiled, s)

        characteristics.append([
            len(s.split()), # number of words
            gunning_fog(s),
            lm2011['pos'],
            lm2011['neg'],
            lm2011['pos'] - lm2011['neg'], # net-tone
            lm2011['unc'],
            lm2011['cpx'],
            find_numbers(s)
        ])

    return characteristics


# ----- Generate output ---------------------------------------------------------------------------

def create_output(sentences, labels, characteristics, pdfpage_sust_start=None, pdfpage_sust_end=None):
    """
    Creates the output dictionary from labels, characteristics, and sentences.
    If there are PDF pages specified for the sustainability statement, adds additional statistics for
    only this part.
    """
    METRICS = ['words', 'foggy', 'lmpos', 'lmneg', 'lmton', 'lmunc', 'lmcpx', 'numbs']
    
    ES_LABELS = [
        'e1_climate', 'e2_pollution', 'e3_water', 'e4_biodiversity', 'e5_waste',
        's1_ownworkforce', 's2_workersvalchain', 's3_affected', 's4_consumers'
    ]

    def agg_metrics(chars, prefix, metrics=METRICS):
        def agg(vals, metric):
            if not vals:
                return 0
            if metric == 'foggy':
                return sum(vals) / len(vals)
            return sum(vals)
        
        result = {f'{prefix}_sents': len(chars)}
        result |= {f'{prefix}_{m}': agg([c[i] for c in chars], m) for i, m in enumerate(metrics)}
        return result

    lc = list(zip(labels, characteristics))

    output = {
        'doc_all_pages': len(set(s[0] for s in sentences)),
        **agg_metrics(characteristics, 'doc_all'),
        **agg_metrics([c for l, c in lc if l != 'other'], 'doc_es'),
        **{f'doc_{label.split("_")[0]}_words': sum(c[0] for l, c in lc if l == label) for label in ES_LABELS},
    }

    if pdfpage_sust_start is not None and pdfpage_sust_end is not None:
        sust_start = int(pdfpage_sust_start)
        sust_end = int(pdfpage_sust_end)
        in_range = lambda page: sust_start <= int(page) <= sust_end
        
        sust_chars = [c for c, s in zip(characteristics, sentences) if in_range(s[0])]
        sust_lc    = [(l, c) for (l, c), s in zip(lc, sentences) if in_range(s[0])]

        output |= {
            'sust_all_pages': len({s[0] for s in sentences if in_range(s[0])}),
            **agg_metrics(sust_chars, 'sust_all'),
            **agg_metrics([c for l, c in sust_lc if l != 'other'], 'sust_es'),
            **{f'sust_{label.split("_")[0]}_words': sum(c[0] for l, c in sust_lc if l == label) for label in ES_LABELS},
        }

    return output


# -------------------------------------------------------------------------------------------------
# ----- Main --------------------------------------------------------------------------------------


def run(document_id: str, pdfpage_sust_start=None, pdfpage_sust_end=None) -> dict:
    sentences = create_sentences(document_id)
    labels = create_labels(sentences)
    lm2011_compiled = load_lm2011()
    characteristics = create_textual_characteristics(lm2011_compiled, sentences)
    return create_output(sentences, labels, characteristics, pdfpage_sust_start, pdfpage_sust_end)


def main():
    output = run(DOCUMENT_ID, pdfpage_sust_start=PDFPAGE_SUST_START, pdfpage_sust_end=PDFPAGE_SUST_END)

    with open(_DIR / 'output.json', 'w') as f:
        json.dump(output, f, indent=4)


if __name__ == "__main__":
    main()