"""Small, deterministic reimbursement vocabulary. Preserve numbers and proper names."""
import re
from difflib import SequenceMatcher
import unicodedata

SCOPE = ("I can only help with reimbursement policies for business travel, meals, home offices, "
         "broadband, learning, transit, fitness, approvals and payouts. Please ask about one of these.")
MISSING = ("The required rate or rule is missing or unclear in the current policy. "
           "Please ask an admin to upload the relevant policy or contact HR/Finance.")

_SOCIAL = re.compile(
    r"(?:hi+|hello+|hey+|namaste|namaskar|नमस्ते|धन्यवाद|नमस्कार|வணக்கம்|নমস্কার|ধন্যবাদ|"
    r"good (?:morning|evening|afternoon|night)|thanks?(?: you)?(?: so much| a lot)?|"
    r"bye|goodbye|shukriya|dhanyavaad|see you)(?: there| reckon| bro)?", re.I)
_OTHER = re.compile(
    r"\b(?:coding|code|debug|programming|program|algorithm|sorting|fibonacci|python|javascript|sql|java|html|trivia|weather|jokes?|"
    r"poems?|recipes?|cricket|football|horoscope|dating|relationship|personal advice|"
    r"world cup|largest|tallest|president|prime minister|planets?|girlfriend|boyfriend|"
    r"career advice|life advice|stock picks?|invest(?:ing|ment)?|movies?|politics|capital (?:city )?of|"
    r"how (?:do|can|should) i (?:get a job|lose weight|save money|make friends|cook|learn|build)|"
    r"tell me (?:a fun fact|something)|what is the (?:population|distance|speed)|"
    r"can we chat|let.s chat|how.s it going|how are you|tell me about yourself|chat with me|what is your name|"
    r"who (?:is|invented|won|wrote|discovered)|write (?:a|an) (?:story|essay|song|function))\b", re.I)
_POLICY = re.compile(r"\b(?:claim|reimburs\w*|expense\w*|policy|policies|allowance|approv\w*|course|certification|training|travel|hotel|visa|meal\w*|trip|broadband|fitness|commute)\b", re.I)


def quick_reply(query):
    text = re.sub(r"[.!?,।🙏👋😊]+", " ", query.casefold()).strip()
    text = " ".join(text.split())
    if text and all(_SOCIAL.fullmatch(part) for part in re.split(r"\s+(?:and )?(?=bye\b|thanks\b|hello\b)", text)):
        if text in ("नमस्ते", "नमस्कार"):
            return "greeting", "नमस्ते! खर्च के क्लेम के बारे में क्या जानना चाहेंगे?"
        if text == "धन्यवाद":
            return "greeting", "आपका स्वागत है!"
        if re.search(r"bye|see you|good night", text):
            return "greeting", "Goodbye! Happy to help with your next claim."
        if re.search(r"thank|shukriya|dhany|धन्यवाद|ধন্যবাদ", text):
            return "greeting", "You're welcome!"
        return "greeting", "Namaste! How can I help with your reimbursement?"
    if re.search(r"\b(?:childcare|daycare|pet care|pet insurance|dental care|wedding expenses?)\b", text):
        return "out_of_scope", MISSING + " " + SCOPE
    if _OTHER.search(text) and not _POLICY.search(text):
        return "out_of_scope", SCOPE
    return None


_TERMS = {
    "broadband": "ब्रॉडबैंड ব্রডব্যান্ড பிராட்பேண்ட்",
    "Bengaluru": "बेंगलुरु बैंगलोर বেঙ্গালুরু பெங்களூரு",
    "foreign": "विदेश विदेशों বিদেশ வெளிநாடு",
    "this": "iska iski iske uska uski इसका इसकी इसके उसका उसकी",
    "cost": "kharcha kharch किराया खर्च खर्चा कीमत कॉस्ट",
    "total": "kul कुल टोटल",
    "approve": "मंजूर अप्रूव",
    "Jaipur": "जयपुर জয়পুর ஜெய்ப்பூர்",
    "hotel": "होटल हॉटेल হোটেল ஹோட்டல்",
    "limit": "सीमा लिमिट मर्यादा সীমা வரம்பு",
    "meals": "khana khaana khane khaane खाने भोजन खाना मील्स খাবার உணவு",
    "days": "din dino dinon दिन दिवस দিন நாட்கள்",
    "nights": "raat raatein raaton रात रातें रात्री রাত இரவுகள்",
    "without meals": "bina khane ke|khana nahi|meals nahi|khana mat jodo|खाना मत जोड़ो|खाने के बिना|बिना भोजन|खाना नहीं",
    "trip": "यात्रा प्रवास ভ্রমণ பயணம்",
    "approval": "मंजूरी स्वीकृति অনুমোদন ஒப்புதல்",
    "London": "लंदन লন্ডন லண்டன்",
    "Mumbai": "मुंबई मुम्बई মুম্বাই மும்பை",
    "Delhi": "दिल्ली দিল্লি டெல்லி",
    "Chennai": "चेन्नई চেন্নাই சென்னை",
    "Kolkata": "कोलकाता কলকাতা கொல்கத்தா",
    "tier": "टियर টিয়ার",
    "how much": "kitna kitni kitne कितना कितनी কত எவ்வளவு",
    "actually": "badlo बदलो",
    "one": "ek एक",
    "two": "दो দুই இரண்டு",
    "three": "teen तीन তিন மூன்று",
    "four": "chaar चार চার நான்கு",
    "five": "paanch पांच पाँच পাঁচ ஐந்து",
}
_WORDS = {v: k for k, terms in _TERMS.items() for v in (terms.split('|') if '|' in terms else terms.split())}
_PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")(?!\w)", re.I)


def _travel_spelling(match):
    # Limit typo repair to travel words, never city names, amounts or free-form prose.
    word = match[0].casefold()
    if word in {"intl", "int'l", "inter national", "inter-national"}:
        return "international"
    for target in ("international", "foreign", "overseas", "domestic"):
        if word.startswith(target[:2]) and SequenceMatcher(None, word, target).ratio() >= 0.84:
            return target
    return match[0]


_TELUGU = re.compile(r"[\u0c00-\u0c7f]")
_TE_CITIES = {
    "Hyderabad": "హైదరాబాద్", "Bengaluru": "బెంగళూరు", "Chennai": "చెన్నై",
    "Mumbai": "ముంబై", "Delhi": "ఢిల్లీ", "Kolkata": "కోల్‌కతా",
    "Pune": "పుణె", "Ahmedabad": "అహ్మదాబాద్", "Jaipur": "జైపూర్",
    "London": "లండన్", "Lucknow": "లక్నో",
}
_TE_WORDS = {
    "Hyderabad": "హైదరాబాదు హైదరాబాదులో హైదరాబాద్లో", "Bengaluru": "బెంగుళూరు",
    "hotel": "హోటల్ హోటలు హోటల్లో బస బసకు బసకి", "limit": "పరిమితి గరిష్ఠంగా గరిష్టంగా లిమిట్",
    "nights": "రాత్రి రాత్రులు రాత్రులకు రాత్రుల రాత్రులకి", "days": "రోజు రోజులు రోజులకు రోజుల",
    "meals": "భోజనం భోజనాలు భోజన భోజనానికి ఆహారం", "cost": "ఖర్చు ఖర్చులు ధర",
    "foreign": "విదేశీ విదేశాల్లో అంతర్జాతీయ", "domestic": "దేశీయ",
    "travel": "ప్రయాణం", "approval": "ఆమోదం అనుమతి", "how much": "ఎంత ఎంతవరకు",
    "broadband": "బ్రాడ్బ్యాండ్", "fitness": "ఫిట్నెస్", "gym": "జిమ్",
    "one": "ఒక ఒకటి", "two": "రెండు", "three": "మూడు", "four": "నాలుగు", "five": "ఐదు",
}
_TE_LOOKUP = {word: key for key, group in _TE_WORDS.items() for word in group.split()}
for name, spelling in _TE_CITIES.items():
    for suffix in ("", "లో", "కు", "కి"):
        _TE_LOOKUP[spelling.replace("\u200c", "") + suffix] = name


def _telugu_reply(answer):
    for prefix, question in (
        ("Which city", "మీరు ఏ నగరానికి వెళ్తున్నారు? నగరం లేదా టైర్ చెప్పండి."),
        ("Which overseas", "మీరు ఏ విదేశీ నగరానికి వెళ్తున్నారు?"),
        ("How many nights", "హోటల్‌లో ఎన్ని రాత్రులు ఉంటారు?"),
        ("How many days", "ఎన్ని రోజులకు భోజన భత్యం లెక్కించాలి?"),
    ):
        if answer.startswith(prefix):
            return question
    answer = re.sub(r"Your (.+) hotel limit is (₹[\d,]+) per night", r"\1 హోటల్ పరిమితి రాత్రికి \2", answer)
    answer = re.sub(r"Meal limit for (\d+) days? is", r"\1 రోజులకు భోజన పరిమితి", answer)
    answer = re.sub(r"(₹[\d,]+) to (₹[\d,]+)", r"\1 నుంచి \2 వరకు", answer)
    answer = re.sub(r"above (₹[\d,]+)", r"\1 దాటితే", answer)
    answer = re.sub(r"Automatic approval \(auto-approved below (₹[\d,]+)\)", r"స్వయంచాలక ఆమోదం (\1 కంటే తక్కువ)", answer)
    for source, target in {
        **_TE_CITIES, "Tier-1 (Metro)": "టైర్-1 (మెట్రో)", "Tier-2": "టైర్-2",
        "Total reimbursement cap:": "గరిష్ఠ రీయింబర్స్‌మెంట్ మొత్తం",
        "Manager approval": "మేనేజర్ ఆమోదం అవసరం", "Finance approval": "ఫైనాన్స్ ఆమోదం అవసరం",
        "full international claim": "మొత్తం విదేశీ ప్రయాణ క్లెయిమ్", "hotel —": "హోటల్ బస —",
        "Eligible meals are capped at": "భోజన పరిమితి రోజుకు", "/day": "",
        "Eligible meals": "భోజన భత్యం", "Alcohol is excluded.": "మద్యం ఖర్చులు వర్తించవు.",
        "(alcohol strictly excluded)": "(మద్యం ఖర్చులు వర్తించవు)",
        "Flights and visas are separate. Check approval again on the full INR claim.":
            "విమాన, వీసా ఖర్చులు వేరు. పూర్తి మొత్తానికి ఆమోదాన్ని మళ్లీ తనిఖీ చేయండి.",
    }.items():
        answer = answer.replace(source, target)
    return answer


def normalize(query):
    query = re.sub(r"\b(?:int'l|intl|inter[ -]national|in[a-z]{8,13}|fo[a-z]{4,7}|ov[a-z]{5,8}|do[a-z]{5,8})\b",
                   _travel_spelling, query, flags=re.I)
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in query)
    telugu = bool(_TELUGU.search(text))
    if telugu:
        text = re.sub(r"(?<=\d)(?=[\u0c00-\u0c7f])", " ", text)
        text = re.sub(r"[\u0c00-\u0c7f\u200c\u200d]+",
                      lambda m: _TE_LOOKUP.get(m[0].replace("\u200c", "").replace("\u200d", ""), m[0]), text)
        text = re.sub(r"\bhotel(?:\s+hotel)+\b", "hotel", text)
    if not telugu and not _PATTERN.search(text) and not re.search(r"\b(?:hai|mein|chahiye|batao|kya|hoga|hogi|milega|bata|btao|karo|karna|kaun|konsa|kitne|kitna|kitni|jodo|bataiye)\b|[ऀ-ॿ]", text, re.I):
        return text, False
    text = re.sub(r"\bdo\s+(?=raat|din)", "two ", text, flags=re.I)
    text = re.sub(r"(?:kaun|कौन)\s+(?:approve|अप्रूव|मंजूर)\s*(?:karega|करेगा)?", "who approves this", text, flags=re.I)
    text = _PATTERN.sub(lambda m: _WORDS[m[0].lower()], text)
    text = re.sub(r"\b(?:ka|ke|ki|me|mein|hai|hain|batao)\b", " ", text, flags=re.I)
    text = re.sub(r"(?<!\w)(?:का|की|के|में|है|क्या|होगा|होगी|लिए|बताओ|कर दो|करो|के लिए)(?!\w)", " ", text)
    text = re.sub(r"\b(?:kya|hoga|hogi|btao|bataiye|liye|milega|kar do|karo)\b", " ", text, flags=re.I)
    return " ".join(text.split()), True


def language_hint(query):
    if _TELUGU.search(query):
        return "Reply in Telugu script. Preserve exact INR amounts and distinguish domestic from overseas travel."
    if re.search(r"[ऀ-ॿ]", query):
        return "Reply in Hindi using Devanagari, preserving the exact INR amounts."
    if re.search(r"[ঀ-৿]", query):
        return "Reply in Bengali."
    if re.search(r"[஀-௿]", query):
        return "Reply in Tamil."
    return "Reply in natural Roman-script Hindi (Hinglish), keeping names and INR amounts."


def localized_reply(query, answer):
    """Localize deterministic replies without changing any policy numbers."""
    if _TELUGU.search(query):
        return _telugu_reply(answer)
    hindi = bool(re.search(r"[ऀ-ॿ]", query))
    for script, prefix in [(r"[ঀ-৿]", "নীতি অনুযায়ী"), (r"[஀-௿]", "கொள்கையின்படி")]:
        if re.search(script, query):
            return f"{prefix} · {answer}"
    questions = {
        "Which city": ("आप किस शहर जा रहे हैं? शहर या Tier 1 / Tier 2 बताइए।",
                       "Aap kis shehar ja rahe hain? City ya Tier 1 / Tier 2 bataiye."),
        "Which overseas": ("आप किस विदेशी शहर जा रहे हैं?", "Aap kis foreign city mein ja rahe hain?"),
        "How many nights": ("आप होटल में कितनी रातें रुकेंगे?", "Aap hotel mein kitni raat rukenge?"),
        "How many days": ("खाने का भत्ता कितने दिनों के लिए जोड़ूँ?", "Khane ka allowance kitne din ka jodun?"),
        "What is the claim": ("क्लेम कितने रुपये का है?", "Claim kitne rupaye ka hai?"),
    }
    for lead, options in questions.items():
        if answer.startswith(lead):
            return options[0 if hindi else 1]
    match = re.fullmatch(r"\*\*Your (.+) hotel limit is (₹[\d,]+) per night\.\*\*", answer)
    if match:
        city, cap = match.groups()
        if hindi:
            return f"**{city} में होटल की अधिकतम सीमा {cap} प्रति रात है।**"
        return f"**{city} mein hotel ki limit {cap} per night hai.**"
    if "Total reimbursement cap:" in answer or "Meal limit for" in answer or "approval" in answer or "Eligible meals" in answer:
        for original, hi, roman in (
            ("Total reimbursement cap:", "कुल प्रतिपूर्ति सीमा", "Kul reimbursement limit"),
            ("Meal limit for", "खाने का भत्ता", "Meal allowance"),
            ("days is", "दिन के लिए", "din ke liye"), ("day is", "दिन के लिए", "din ke liye"),
            ("Eligible meals are capped at", "खाने की अधिकतम सीमा", "Khane ki limit"),
            ("Eligible meals", "खाने का भत्ता", "Khane ka allowance"),
            ("Alcohol is excluded.", "शराब शामिल नहीं है।", "Alcohol cover nahi hota."),
            ("Manager approval", "मैनेजर की मंज़ूरी चाहिए", "Manager ki approval chahiye"),
            ("Finance approval", "फ़ाइनेंस की मंज़ूरी चाहिए", "Finance ki approval chahiye"),
        ):
            answer = answer.replace(original, hi if hindi else roman)
        return answer
    return ("नीति के अनुसार · " if hindi else "Policy ke hisaab se · ") + answer
