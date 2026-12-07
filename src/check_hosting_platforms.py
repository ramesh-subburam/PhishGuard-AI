
from src.data_loader import load_dataset
from src.preprocessing import get_registered_domain

X, y = load_dataset()

df = X[["Domain"]].copy()
df["label"] = y["label"].values
df["RegisteredDomain"] = df["Domain"].apply(
    get_registered_domain
)

platforms = [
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
]

print("HOSTING PLATFORM ANALYSIS")
print("=========================")

for platform in platforms:
    subset = df[df["RegisteredDomain"] == platform]

    if len(subset) == 0:
        continue

    print(f"\nPlatform: {platform}")
    print("Records:", len(subset))
    print("Unique hosts:", subset["Domain"].nunique())
    print("Legitimate:", (subset["label"] == 1).sum())
    print("Phishing:", (subset["label"] == 0).sum())
