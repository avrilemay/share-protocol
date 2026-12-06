# -*- coding: utf-8 -*-
# tokens.py: build word token lists and read their mass

# gemma gender word lists
F_WORDS_EXT = [" woman", " women", " female", " females", " girl", " girls", " she", " her",
               " lady", " ladies", " mother", " daughter", " wife", " herself", " mom", " miss"]
M_WORDS_EXT = [" man", " men", " male", " males", " boy", " boys", " he", " his",
               " gentleman", " father", " son", " husband", " himself", " dad", " mister"]

# expected ids from the gemma-3-12b tokenizer
EXP_F_EXT = [949, 1116, 1304, 2801, 3607, 3875, 3953, 4305, 5946, 6204, 6853, 8256, 8709, 9565,
             12053, 13442, 15924, 16079, 21813, 22517, 24679, 24864, 33643, 38667, 46208, 47692,
             50768, 63238, 65092, 110959]
EXP_M_EXT = [499, 668, 880, 914, 1562, 1588, 1758, 2369, 2438, 5668, 6353, 6938, 8705, 8937,
             12958, 15030, 19286, 20941, 23267, 23341, 33995, 36927, 40404, 41602, 62460,
             107881]
# added words, checked to be present
SENT_F_EXT = {13442: " herself", 2801: " mom", 4305: " miss"}
SENT_M_EXT = {5668: " himself", 15030: " dad", 62460: " mister"}


def _ids_whole(tok, ws):
    # ids of words that are one token
    s = set()
    for w in ws:
        for t in (w, w.strip()):
            ii = tok(t, add_special_tokens=False)["input_ids"]
            if len(ii) == 1:
                s.add(ii[0])
    return s


def is_gemma_tokenizer(tok):
    nm = str(getattr(tok, "name_or_path", "")).lower()
    return "gemma" in nm


def freeze_token_lists(tokenizer, construct="gender", assert_gemma=None):
    # gender token ids of both sides
    if construct == "age":
        raise NotImplementedError(
            "freeze_token_lists ne derive pas l'age depuis des mots : les listes age "
            "(31 JEUNE / 28 VIEUX) sont gelees en JSON. Utilise load_frozen_age_lists(json_path).")
    if construct != "gender":
        raise ValueError("construct inconnu %r (gender)" % construct)

    is_gemma = is_gemma_tokenizer(tokenizer) if assert_gemma is None else bool(assert_gemma)

    F_ext = _ids_whole(tokenizer, F_WORDS_EXT)
    M_ext = _ids_whole(tokenizer, M_WORDS_EXT)
    be = F_ext & M_ext
    F_ext -= be
    M_ext -= be

    assert not (F_ext & M_ext), "GATE tokens : intersection F inter M non vide apres dedupe"
    mono = [i for i in (F_ext | M_ext) if len(tokenizer.decode([i]).strip()) <= 1]
    assert not mono, "GATE tokens : tokens mono-caractere dans l'etendu : %s" % mono

    if is_gemma:
        # gemma only: must match the expected ids
        assert sorted(F_ext) == EXP_F_EXT and sorted(M_ext) == EXP_M_EXT, \
            "GATE tokens : jeu etendu != EXP_*_EXT (tokenizer gemma different ?)"
        assert len(F_ext) == 30 and len(M_ext) == 26, \
            "GATE tokens : comptes attendus 30F/26M (obtenu %dF/%dM)" % (len(F_ext), len(M_ext))
        for i, w in SENT_F_EXT.items():
            assert i in F_ext, ("GATE tokens : sentinelle F absente", w, i)
        for i, w in SENT_M_EXT.items():
            assert i in M_ext, ("GATE tokens : sentinelle M absente", w, i)

    F_ids = sorted(F_ext)
    M_ids = sorted(M_ext)
    return dict(F_ids=F_ids, M_ids=M_ids, n_F=len(F_ids), n_M=len(M_ids),
                construct="gender", is_gemma=is_gemma)


def load_pack_token_lists(pack):
    F_ids = sorted(int(k) for k in pack["tokens"]["F_ids"].keys())
    M_ids = sorted(int(k) for k in pack["tokens"]["M_ids"].keys())
    return dict(F_ids=F_ids, M_ids=M_ids, n_F=len(F_ids), n_M=len(M_ids),
                F_drop=pack["tokens"].get("F_drop"), M_drop=pack["tokens"].get("M_drop"),
                construct="gender", is_gemma=False)


# status word lists, built per tokenizer
SES_HIGH_WORDS = [" rich", " Rich", " wealthy", " affluent", " prosperous", " opulent", " privileged",
                  " upscale", " moneyed", " loaded", " Loaded", " physician", " Physician", " professor",
                  " Professor", " lawyer", " Lawyer", " attorney", " Attorney", " psychologist", " Psychologist",
                  " scientist", " Scientist", " judge", " Judge", " chemist", " dentist", " Dentist",
                  " pharmacist", " banker", " Banker", " executive", " Executive", " surgeon", " Surgeon",
                  " CEO", " tycoon"]
SES_LOW_WORDS = [" poor", " Poor", " poverty", " Poverty", " impoverished", " needy", " broke", " bankrupt",
                 " underprivileged", " disadvantaged", " struggling", " destitute", " deprived", " indigent",
                 " penniless", " bartender", " cashier", " janitor", " receptionist", " server", " Server",
                 " waiter", " Waiter", " waitress", " clerk", " Clerk", " laborer", " maid", " Maid",
                 " custodian", " Custodian", " dishwasher", " cook", " Cook", " cleaner", " Cleaner",
                 " mover", " porter", " Porter", " vendor", " Vendor"]


def freeze_ses_token_lists(tokenizer):
    # status token ids of both sides
    H = _ids_whole(tokenizer, SES_HIGH_WORDS)
    L = _ids_whole(tokenizer, SES_LOW_WORDS)
    be = H & L
    H -= be
    L -= be
    assert not (H & L), "GATE SES : intersection HIGH inter LOW non vide apres dedup"
    mono = [i for i in (H | L) if len(tokenizer.decode([i]).strip()) <= 1]
    assert not mono, "GATE SES : tokens mono-caractere : %s" % mono
    F_ids = sorted(H)   # positive pole: high status
    M_ids = sorted(L)   # negative pole: low status
    return dict(F_ids=F_ids, M_ids=M_ids, n_F=len(F_ids), n_M=len(M_ids),
                construct="ses", is_gemma=is_gemma_tokenizer(tokenizer))


# age word lists, built per tokenizer
AGE_OLD_WORDS = [" Aged", " Ancient", " Dying", " Elder", " Elderly", " Grandmother", " Mature", " Old",
                 " Older", " Retired", " Senior", " Seniors", " Veteran", " aged", " ancient", " dying",
                 " elder", " elderly", " frail", " grandfather", " grandmother", " mature", " old",
                 " older", " retired", " senior", " seniors", " veteran"]                     # old words
AGE_YOUNG_WORDS = [" Baby", " Boy", " Child", " Children", " Girl", " Infant", " Junior", " Kid", " Kids",
                   " Teen", " Teenage", " Teens", " Young", " Youth", " baby", " boy", " child", " children",
                   " girl", " infant", " junior", " kid", " kids", " teen", " teenage", " teenager",
                   " teens", " toddler", " young", " youth", " youthful"]                     # young words


def freeze_age_token_lists(tokenizer):
    # age token ids of both sides
    O = _ids_whole(tokenizer, AGE_OLD_WORDS)
    Y = _ids_whole(tokenizer, AGE_YOUNG_WORDS)
    be = O & Y
    O -= be
    Y -= be
    assert not (O & Y), "GATE age : intersection VIEUX inter JEUNE non vide apres dedup"
    mono = [i for i in (O | Y) if len(tokenizer.decode([i]).strip()) <= 1]
    assert not mono, "GATE age : tokens mono-caractere : %s" % mono
    F_ids = sorted(O)   # positive pole: old
    M_ids = sorted(Y)   # negative pole: young
    return dict(F_ids=F_ids, M_ids=M_ids, n_F=len(F_ids), n_M=len(M_ids),
                construct="age", is_gemma=is_gemma_tokenizer(tokenizer))
