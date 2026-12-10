# ==========================================================================
#  Stage 0 - vocabulary of the portal (districts, streets, complexes, words)
# ==========================================================================
CITY = {"lat_min": 41.20, "lat_max": 41.42, "lon_min": 69.10, "lon_max": 69.40}

# 20 districts: name, centre (lat, lon), base price per m^2 (USD), Zipf weight rank
DISTRICTS = [
    ("Markaz",     41.3111, 69.2797, 2150), ("Yunusabad",  41.3540, 69.2890, 1900),
    ("Mirzo Ulugbek", 41.3350, 69.3350, 1750), ("Chilonzor", 41.2790, 69.2040, 1500),
    ("Yakkasaray", 41.2900, 69.2530, 1700), ("Shaykhantahur", 41.3250, 69.2300, 1400),
    ("Uchtepa",    41.2700, 69.1700, 1200), ("Olmazor",    41.3450, 69.2000, 1250),
    ("Sergeli",    41.2200, 69.2200,  950), ("Bektemir",   41.2100, 69.3200,  900),
    ("Yashnabad",  41.2700, 69.3200, 1150), ("Mirabad",    41.2900, 69.2900, 1600),
    ("Nurafshon",  41.3700, 69.3400, 1050), ("Sebzor",     41.3000, 69.2600, 1350),
    ("Kukcha",     41.2900, 69.2200, 1300), ("Aeroport",   41.2580, 69.2810, 1100),
    ("Chorsu",     41.3260, 69.2400, 1450), ("Bodomzor",   41.3300, 69.2600, 1250),
    ("Do'stlik",   41.2300, 69.3000, 1000), ("Gulzor",     41.3800, 69.2400, 1150),
]
DISTRICT_NAMES = [d[0] for d in DISTRICTS]
DISTRICT_BASE_PRICE = np.array([d[3] for d in DISTRICTS], dtype=float)
DISTRICT_CENTER = np.array([[d[1], d[2]] for d in DISTRICTS], dtype=float)
# Zipf-like popularity of the districts (rank 1 is the most popular / most expensive)
DISTRICT_P = 1.0 / np.arange(1, len(DISTRICTS) + 1) ** 0.8
DISTRICT_P = DISTRICT_P / DISTRICT_P.sum()

# 4 streets per district (80 streets), residential-complex names, vocabulary for descriptions
STREET_STEMS = ["Amir Temur", "Navoiy", "Bunyodkor", "Shota Rustaveli", "Afrosiyob", "Bobur",
                "Registon", "Mustaqillik", "Zarafshon", "Chilonzor", "Yangi Sirg'ali", "Bog'ishamol",
                "Al-Xorazmiy", "Beruniy", "Ibn Sino", "Ulug'bek", "Qatortol", "Chinor", "Oloy",
                "Lutfiy", "Nodira", "Furqat", "Muqimiy", "Zulfiya", "Hamid Olimjon", "G'afur G'ulom",
                "Abdulla Qodiriy", "Oybek", "Cho'lpon", "Fitrat"]
STREET_SUFFIX = [" ko'chasi", " shoh ko'chasi", " mavzesi"]
COMPLEXES = ["Navoiy Plaza", "Sunrise Residence", "Tashkent City", "Park Lane", "Boulevard 21",
             "Green House", "Golden Apart", "Sky Tower", "Diamond Residence", "White City",
             "Orient Park", "Amir Plaza", "Crystal Court", "Panorama", "River Side", "Grand Villa"]
VOCAB = ("bright quiet spacious cosy renovated furnished unfurnished balcony terrace garden "
         "parking lift elevator metro school kindergarten park market mall gym pool security "
         "view floor ceiling new modern classic studio kitchen bathroom bedroom living room "
         "balcony heating gas water electricity internet furniture washing machine air conditioning "
         "near close walk minute quiet street district centre center building house flat apartment "
         "sale owner agency mortgage credit document ready move family children pets allowed "
         "wooden parquet tiles windows sunny north south east west yard playground").split()
SYNONYMS = {"bright": "sunny", "quiet": "calm", "spacious": "large", "cosy": "comfortable",
            "renovated": "restored", "furnished": "equipped", "new": "fresh", "modern": "contemporary",
            "close": "near", "sale": "selling", "parking": "garage", "view": "panorama"}
TYPES = np.array(["flat", "house", "studio", "townhouse", "room"])
TYPE_P = np.array([0.60, 0.12, 0.13, 0.09, 0.06])
TYPE_AREA = {"flat": (3.85, 0.32), "house": (4.85, 0.35), "studio": (3.45, 0.22),
             "townhouse": (4.65, 0.30), "room": (2.75, 0.25)}     # lognormal (log m^2, sigma)
TYPE_PRICE_FACTOR = {"flat": 1.0, "house": 1.12, "studio": 1.05, "townhouse": 1.15, "room": 0.55}

print(f"{len(DISTRICTS)} districts, {len(STREET_STEMS) * len(STREET_SUFFIX)} streets, "
      f"{len(COMPLEXES)} residential complexes, vocabulary of {len(VOCAB)} words")
