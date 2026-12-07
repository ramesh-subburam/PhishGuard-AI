
# Features intended to be calculated from the URL itself.
# Domain is used separately for grouping during evaluation.
import tldextract
URL_ONLY_FEATURES = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "CharContinuationRate",
    "URLCharProb",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]

# Reduced feature set: straightforward URL characteristics.
# Excludes potentially dataset-specific engineered features.

REDUCED_URL_FEATURES = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLDLength",
    "NoOfSubDomain",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS",
]


def select_url_features(X):
    """Return only the selected URL-derived features."""

    missing = [
        column
        for column in URL_ONLY_FEATURES
        if column not in X.columns
    ]

    if missing:
        raise ValueError(f"Missing required features: {missing}")

    return X[URL_ONLY_FEATURES].copy()

def get_registered_domain(domain):
    """
    Extract the registered domain (eTLD+1).

    Examples:
    www.google.com       -> google.com
    login.example.co.uk  -> example.co.uk
    a.b.example.org      -> example.org
    """

    extracted = tldextract.extract(str(domain))

    if extracted.domain and extracted.suffix:
        return f"{extracted.domain}.{extracted.suffix}"

    return str(domain).lower()

SHARED_HOSTING_DOMAINS = {
    "web.app",
    "firebaseapp.com",
    "repl.co",
    "weeblysite.com",
    "workers.dev",
    "square.site",
    "xsph.ru",
    "dweb.link",
    "godaddysites.com",
    "pantheonsite.io",
    "duckdns.org",
    "weebly.com",
    "webwave.dev",
    "glitch.me",
    "wixsite.com",
}


def get_evaluation_group(domain):
    """
    Group ordinary websites by registered domain.

    For known shared hosting platforms, group by
    individual hostname instead of the platform.
    """

    hostname = (
        str(domain)
        .strip()
        .lower()
        .rstrip(".")
    )

    if hostname.startswith("www."):
        hostname = hostname[4:]

    extracted = tldextract.extract(hostname)

    registered_domain = (
        f"{extracted.domain}.{extracted.suffix}"
        if extracted.domain and extracted.suffix
        else hostname
    )

    if registered_domain in SHARED_HOSTING_DOMAINS:
        return hostname

    return registered_domain

def select_reduced_url_features(X):
    """Return only the reduced URL feature set."""

    missing = [
        column for column in REDUCED_URL_FEATURES
        if column not in X.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    return X[REDUCED_URL_FEATURES].copy()
