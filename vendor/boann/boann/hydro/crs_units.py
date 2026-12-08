"""Boann 12.5.0 (2026-12-07 CRS and units review): does a case's coordinate system measure in metres?

Boann computes in SI: the cell size of the DEM is read as metres, depths as metres. A grid in
feet or in degrees runs without an error and gives a wrong flood (a 10 ft cell read as 10 m),
and its GeoTIFFs would say "m". unit_problem() names the trouble for a Crs (outputs.Crs) so
`boann run` can stop before the solver starts. A case with no crs and no .prj is not judged.

Standard library only. NOT_METRE is the list of projected EPSG codes whose axes are not the
metre (US survey foot, foot, yards, chains, links, the kilometre), read
from the EPSG registry (PROJ 9.8.1, EPSG v12.029) - codes are facts, no text of the registry is
kept. A code newer than the list passes; give such a system as a .prj and its WKT is read.
"""
import re

_NOT_METRE_TEXT = """
2066 2136 2155 2159-2160 2194 2204 2222-2289 2314 2867-2930 2964-2968 2992 2994 3080 3089 3091
3102 3139-3140 3167 3359 3361 3363 3365 3404 3407 3417-3438 3441-3446 3451-3459 3479 3481 3483
3485 3487 3490 3492 3494 3496 3498 3500 3502 3504 3506 3508 3510 3512 3515 3517 3519 3521 3523
3525 3527 3529 3531 3533 3535 3537 3539 3541 3543 3545 3547 3549 3551 3553 3560-3570 3582 3584
3586 3588 3590 3593 3598 3600 3605 3608 3610 3612 3614 3616 3618 3620 3622 3624 3626 3628 3630
3632 3634 3636 3640 3642 3644 3646 3648 3650 3652 3654 3656 3658 3660 3662 3664 3668 3670 3672
3674 3676-3677 3679-3680 3682-3683 3686 3688 3690 3692 3696 3698 3700 3728-3739 3753-3760
3991-3992 4217 4399-4413 4418-4433 4438-4439 4455-4457 5472 5588-5589 5623-5625 5646 5654-5655
6128-6129 6141 6200-6202 6391 6405 6407 6409 6411 6413 6416 6418 6420 6422 6424 6426 6428 6430
6432 6434 6436 6438 6441 6443 6445 6447 6449 6451 6453 6455 6457 6459 6461 6463 6465 6467 6469
6471 6473 6475 6477 6479 6484 6486 6488 6490 6492 6494 6496 6499 6501 6503 6505 6507 6510 6515
6517 6519 6521 6523 6525 6527 6529 6531 6533 6535 6537 6539 6541 6543 6545 6547 6549 6551 6553
6555 6557 6559 6561 6563 6565 6568 6570 6572 6574 6576 6578 6582 6584 6586 6588 6590 6593 6595
6597 6599 6601 6603 6605 6607 6609 6612 6614 6616 6618 6625-6627 6633 6785 6787 6789 6791 6793
6795 6797 6799 6801 6803 6805 6807 6809 6811 6813 6815 6817 6819 6821 6823 6825 6827 6829 6831
6833 6835 6837 6839 6841 6843 6845 6847 6849 6851 6853 6855 6857 6859 6861 6863 6868 6880 6885
6887 6923 6925 6966 6997 7057-7070 7119-7128 7132 7258 7260 7262 7264 7266 7268 7270 7272 7274
7276 7278 7280 7282 7284 7286 7288 7290 7292 7294 7296 7298 7300 7302 7304 7306 7308 7310 7312
7314 7316 7318 7320 7322 7324 7326 7328 7330 7332 7334 7336 7338 7340 7342 7344 7346 7348 7350
7352 7354 7356 7358 7360 7362 7364 7366 7368 7370 7587-7645 8035-8036 8065-8068 8091 8093 8096
8098 8100 8102 8104 8106 8108 8110 8112 8114 8116 8118 8120 8122 8124 8126 8128 8130 8132 8134
8136 8138 8140 8142 8144 8146 8148 8150 8152 8154 8156 8158 8160 8162 8164 8166 8168 8170 8172
8177 8180 8182 8185 8189 8193 8197 8200 8202 8204 8206 8208 8210 8213 8216 8220 8224 8226 8312
8314 8316 8318 8320 8322 8324 8326 8328 8330 8332 8334 8336 8338 8340 8342 8344 8346 8348 8380
8382 8384 8387 8518-8529 8531 8533-8536 8538-8540 9748-9749 10481 10516 10622 10911-10916
10980-10987 20050 22300 23301-23333 24100 24370-24374 24382 24571 26729-26760 26766-26787
26791-26799 26801-26803 26811-26813 26847-26870 27291-27292 29871-29872 30200 32001-32003
32005-32031 32033-32058 32064-32067 32074-32077 32099 32164-32167 32664-32667
"""


def _ranges(text):
    out = []
    for w in text.split():
        a, _, b = w.partition("-")
        out.append((int(a), int(b or a)))
    return tuple(out)


NOT_METRE = _ranges(_NOT_METRE_TEXT)

# the geographic (longitude / latitude, 2D and 3D) EPSG codes, the same registry. Not every code
# from 4000 to 4999 is one (EPSG:4487 is a Mexican UTM zone) and many are outside (EPSG:6318,
# NAD83(2011)).
_GEOGRAPHIC_TEXT = """
3819 3821 3823-3824 3888-3889 3906 4001-4025 4027-4036 4040-4047 4052-4055 4074-4075 4080-4081
4120-4176 4178-4185 4188-4216 4218-4289 4291-4304 4306-4319 4322 4324 4326-4327 4329 4339 4341
4343 4345 4347 4349 4351 4353 4355 4357 4359 4361 4363 4365 4367 4369 4371 4373 4375 4377 4379
4381 4383 4386 4388 4463 4466 4469-4470 4472 4475 4480 4482-4483 4490 4555 4557-4558 4600-4646
4657-4765 4801-4811 4813-4821 4823-4824 4883 4885 4887 4889 4891 4893 4895 4898 4900-4904 4907
4909 4921 4923 4925 4927 4929 4931 4933 4935 4937 4939 4941 4943 4945 4947 4949 4951 4953 4955
4957 4959 4961 4963 4965 4967 4969 4971 4973 4975 4977 4979 4981 4983 4985 4987 4989 4991 4993
4995 4997 4999 5012-5013 5132 5228-5229 5233 5245-5246 5251-5252 5263-5264 5323-5324 5340 5342
5353-5354 5359-5360 5364-5365 5370-5373 5380-5381 5392-5393 5451 5464 5467 5488-5489 5524 5527
5545-5546 5560-5561 5592-5593 5681 5830 5885-5886 6134-6135 6207 6310-6311 6318-6319 6321-6322
6324-6325 6364-6365 6667-6668 6705-6706 6782-6783 6881-6883 6892 6894 6979-6980 6982-6983
6986-6987 6989-6990 7034-7042 7072-7073 7084-7088 7133 7135-7136 7138-7139 7372-7373 7657 7659
7661 7663 7665 7678 7680 7682-7683 7685-7686 7797-7798 7816 7843-7844 7880-7881 7885-7886
7900-7912 7915 7917 7919 7921 7923 7925 7927 7929 7931 8042-8043 8085-8086 8231-8232 8235 8237
8239-8240 8244 8246 8248-8249 8251-8252 8254-8255 8351 8399 8403 8426-8428 8430-8431 8449 8542
8544-8545 8684-8685 8694 8698-8699 8817-8818 8860 8888 8899-8902 8906-8907 8916 8918 8920 8922
8924 8926 8928 8930 8932 8934 8936 8938 8940 8942 8944 8946 8948-8949 8972-9000 9002-9003
9005-9006 9008-9009 9011-9014 9016-9019 9053-9057 9059-9069 9071-9072 9074-9075 9139-9140
9147-9148 9152-9153 9183-9184 9248 9251 9253 9267 9293-9294 9299 9308-9309 9332-9333 9364 9372
9379-9380 9384 9403 9453 9469-9470 9474-9475 9546-9547 9695-9696 9701-9702 9739 9754-9755 9758
9763 9776-9779 9781-9784 9866 9871 9893 9939 9964 9969 9974 9989-9990 10158 10175 10177-10178
10185 10191 10196 10204 10209 10214 10219 10224 10229 10237 10249 10252 10256 10260 10265 10268
10272 10277 10283-10284 10298-10300 10304-10305 10307 10309-10312 10327-10328 10345-10346
10413-10414 10468 10474-10475 10570-10571 10605-10606 10623 10628 10635-10636 10638-10639
10670-10673 10689-10690 10724-10725 10735-10736 10738-10739 10758 10761-10762 10780-10781
10784-10785 10790-10791 10799-10800 10806-10807 10830-10831 10849 10860 10874-10875 10891-10892
10898 10909-10910 10940-10941 10951-10952 10955-10956 10958-10959 10967-10968 11042-11043 20033
20040-20041 20045-20046
"""
GEOGRAPHIC = _ranges(_GEOGRAPHIC_TEXT)


def epsg_geographic(code):
    """True for a geographic EPSG code (coordinates in degrees)."""
    if code is None:
        return False
    c = int(code)
    return any(a <= c <= b for a, b in GEOGRAPHIC)


def epsg_not_metre(code):
    """True for a projected EPSG code of the list (its axes are not metres)."""
    if code is None:
        return False
    c = int(code)
    return any(a <= c <= b for a, b in NOT_METRE)


_UNIT_RE = re.compile(r'\b(LENGTHUNIT|UNIT)\s*\[\s*"([^"]*)"\s*,\s*([-+0-9.eE]+)', re.I)
_ANGLE_WORDS = ("degree", "radian", "grad", "gon", "arc")


def wkt_linear_unit(wkt):
    """(name, metres per unit) of a projected WKT's horizontal axes, or None when the text is
    not a projected system or names no unit. WKT 1 (PROJCS ... UNIT) and WKT 2 (PROJCRS ...
    LENGTHUNIT); the vertical part of a compound system is not read."""
    w = wkt or ""
    m = re.search(r"\bPROJ(?:CS|CRS|ECTEDCRS)\s*\[", w, re.I)
    if not m:
        return None
    part = w[m.start():]
    v = re.search(r"\bVERT(?:_CS|CS|CRS|ICALCRS)\s*\[", part, re.I)
    if v:
        part = part[:v.start()]
    found = None
    for kind, name, factor in _UNIT_RE.findall(part):
        if any(a in name.lower() for a in _ANGLE_WORDS):
            continue
        try:
            found = (name, float(factor))
        except ValueError:
            pass
    return found


def unit_problem(crs):
    """'' when the Crs is in metres (or is empty / cannot be judged), else one sentence that
    says what it is in. `crs` is an outputs.Crs (epsg, wkt, geographic, label())."""
    if not crs:
        return ""
    if crs.geographic:
        return ("the coordinate system ({}) is in degrees of longitude and latitude"
                .format(crs.label()))
    unit = wkt_linear_unit(crs.wkt) if crs.wkt else None
    if unit is not None:
        name, factor = unit
        if abs(factor - 1.0) > 1e-4:
            return ("the coordinate system ({}) measures in {} ({:.10g} m)"
                    .format(crs.label(), name or "a unit that is not the metre", factor))
        return ""
    if epsg_not_metre(crs.epsg):
        return "the coordinate system (EPSG:{}) does not measure in metres (feet, in nearly every such system)".format(crs.epsg)
    return ""


def stop_message(problem, source=None):
    """The whole message of the stop, for the command line."""
    where = " (from {})".format(source) if source else ""
    return ("{}{}. Boann computes in metres: the DEM's cell size and heights, depths, the "
            "Manning grid and every length in the case are read as metres, so this grid would "
            "run and give a wrong flood. Reproject the DEM to a metre system first (a UTM zone, "
            "for example gdalwarp -t_srs EPSG:26914 -tr 10 10) and convert heights in feet to "
            "metres. If the grid really is in metres and only the label is wrong, correct the "
            "crs key or the .prj beside the DEM.".format(problem, where))
