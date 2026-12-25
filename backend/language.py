"""Small, deterministic reimbursement vocabulary. Preserve numbers and proper names."""
import re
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
    "hotel": "होटल हॉटेल হোটেল ஹோட்டல்",
    "limit": "सीमा लिमिट मर्यादा সীমা வரம்பு",
    "meals": "khana khaana खाने भोजन खाना খাবার உணவு",
    "days": "din dino dinon दिन दिवस দিন நாட்கள்",
    "nights": "raat raatein raaton रात रातें रात्री রাত இரவுகள்",
    "without meals": "bina khane ke|khana nahi|meals nahi|बिना भोजन|खाना नहीं",
    "trip": "यात्रा प्रवास ভ্রমণ பயணம்",
    "approval": "मंजूरी स्वीकृति অনুমোদন ஒப்புதல்",
    "London": "लंदन লন্ডন லண்டன்",
    "Mumbai": "मुंबई मुम्बई মুম্বাই மும்பை",
    "Delhi": "दिल्ली দিল্লি டெல்லி",
    "Chennai": "चेन्नई চেন্নাই சென்னை",
    "Kolkata": "कोलकाता কলকাতা கொல்கத்தா",
    "Jaipur": "जयपुर জয়পুর ஜெய்ப்பூர்",
    "tier": "टियर টিয়ার",
    "how much": "kitna kitni kitne कितना कितनी কত எவ்வளவு",
    "actually": "badlo बदलो",
    "two": "दो দুই இரண்டு",
    "three": "तीन তিন மூன்று",
    "four": "चार চার நான்கு",
    "five": "पांच पाँच পাঁচ ஐந்து",
}
_WORDS = {v: k for k, terms in _TERMS.items() for v in (terms.split('|') if '|' in terms else terms.split())}
_PATTERN = re.compile(r"(?<!\w)(?:" + "|".join(sorted(_WORDS, key=len, reverse=True)) + r")(?!\w)", re.I)


def normalize(query):
    text = "".join(str(unicodedata.decimal(c)) if c.isdecimal() else c for c in query)
    if not _PATTERN.search(text) and not re.search(r"\b(?:hai|mein|chahiye|batao)\b", text, re.I):
        return text, False
    text = _PATTERN.sub(lambda m: _WORDS[m[0].lower()], text)
    text = re.sub(r"\b(?:ka|ke|ki|me|mein|hai|hain|batao)\b", " ", text, flags=re.I)
    return " ".join(text.split()), True


def localized_reply(query, answer):
    """Use a local-language introduction while keeping policy amounts and labels verbatim."""
    for script, prefix in [(r"[ऀ-ॿ]", "नीति के अनुसार"), (r"[ঀ-৿]", "নীতি অনুযায়ী"),
                           (r"[஀-௿]", "கொள்கையின்படி")]:
        if re.search(script, query):
            return f"{prefix} · {answer}"
    if "hotel limit is" in answer:
        return answer.replace("Your ", "").replace("hotel limit is", "hotel ki limit").replace("per night.", "per night hai.")
    if "Meal limit for" in answer:
        return answer.replace("Meal limit for", "Meal allowance").replace("days is", "din ke liye")
    return f"Policy ke hisaab se · {answer}"
