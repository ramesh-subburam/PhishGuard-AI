
from src.preprocessing import get_registered_domain

test_domains = [
    "www.google.com",
    "login.example.co.uk",
    "a.b.example.org",
    "www.town.minamichita.lg.jp",
    "service-mitld.firebaseapp.com",
]

print("REGISTERED DOMAIN TEST")
print("----------------------")

for domain in test_domains:
    result = get_registered_domain(domain)
    print(f"{domain:40} -> {result}")
