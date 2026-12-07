
import string
import ipaddress
from urllib.parse import urlsplit

import tldextract


SEPARATE_SPECIAL_CHARS = {"?", "&", "="}


def extract_url_features(url):
    """
    Extract 15 consistent URL-only features.

    These are our own documented feature definitions.
    They are not claimed to reproduce the original
    PhiUSIIL feature-generation formulas.
    """

    if not isinstance(url, str) or not url.strip():
        raise ValueError("URL must be a non-empty string.")

    url = url.strip()

    if "://" in url:
        parsed = urlsplit(url)
    else:
        parsed = urlsplit("//" + url)

    domain = (parsed.hostname or "").lower().rstrip(".")

    if not domain:
        raise ValueError("Could not extract a hostname from URL.")

    # Basic URL features
    url_length = len(url)
    domain_length = len(domain)

    # IP address detection
    try:
        ipaddress.ip_address(domain)
        is_domain_ip = 1
    except ValueError:
        is_domain_ip = 0

    # TLD and subdomain features
    extracted = tldextract.extract(domain)

    tld_length = len(extracted.suffix)

    subdomain_count = (
        len(extracted.subdomain.split("."))
        if extracted.subdomain
        else 0
    )

    # Character features
    letters = sum(char.isalpha() for char in url)
    letter_ratio = letters / url_length

    digits = sum(char.isdigit() for char in url)
    digit_ratio = digits / url_length

    # Special character features
    equals_count = url.count("=")
    question_count = url.count("?")
    ampersand_count = url.count("&")

    special_count = sum(
        char in string.punctuation
        and char not in SEPARATE_SPECIAL_CHARS
        for char in url
    )

    special_ratio = special_count / url_length

    # HTTPS feature
    is_https = int(parsed.scheme.lower() == "https")

    # Return 15 features
    return {
        "URLLength": url_length,
        "DomainLength": domain_length,
        "IsDomainIP": is_domain_ip,
        "TLDLength": tld_length,
        "NoOfSubDomain": subdomain_count,
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": round(letter_ratio, 3),
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": round(digit_ratio, 3),
        "NoOfEqualsInURL": equals_count,
        "NoOfQMarkInURL": question_count,
        "NoOfAmpersandInURL": ampersand_count,
        "NoOfOtherSpecialCharsInURL": special_count,
        "SpacialCharRatioInURL": round(special_ratio, 3),
        "IsHTTPS": is_https,
    }
