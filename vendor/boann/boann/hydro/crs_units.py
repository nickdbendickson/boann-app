"""Boann 12.5.0 (2026-12-07 CRS and units review): does a case's coordinate system measure in metres?

Boann computes in SI: the cell size of the DEM is read as metres, depths as metres. A grid in
feet or in degrees runs without an error and gives a wrong flood (a 10 ft cell read as 10 m),
and its GeoTIFFs would say "m". unit_problem() names the trouble for a Crs (outputs.Crs) so
`boann run` can stop before the solver starts. A case with no crs and no .prj is not judged.

Standard library only. NOT_METRE is the list of projected EPSG codes whose axes are not the
metre (US survey foot, foot, yards, chains, links, the kilometre), read
from the EPSG registry (PROJ 9.8.1, EPSG v12.029) - codes are facts, no text of the registry is
kept - and, since Boann 14.1.0, of the ESRI codes PROJ 9.8.1 has (ArcGIS Pro 3.6) from 37000 up
(State Plane feet, ESRI:102720, among them) and the few below it EPSG has no system for (NAD27
Michigan, Hawaii, Puerto Rico and St Croix in feet; ESRI_BELOW); GEOGRAPHIC holds the geographic
codes of both registries (ESRI's from 37000 up, and ESRI:4305).
A code newer than the lists passes; give such a system as a .prj and its WKT is read.
COMPOUND (Boann 14.1.0) lists the registry's compound codes whose horizontal part these lists
stop, with their heights' unit and vertical datum.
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


# ESRI's codes (Boann 14.1.0): a bare 102720 (ND North ft, as ArcGIS shows it) passed before, ran
# in feet and stopped writing its GeoTIFFs. Below 37000 an ArcGIS WKID is the EPSG code of the same
# system, so Boann reads a bare code there as EPSG's, except the 34 codes PROJ has only as ESRI's,
# with no EPSG system of that number (ESRI_BELOW: EPSG:26788 is "crs not found"). ESRI:4812 is
# not one: EPSG:4812 is another system, and Boann reads a bare 4812 as that.
ESRI_BELOW = _ranges("""
2181-2187 4305 20062-20063 24721 26761-26765 26788-26790 30591-30592 31491-31495 31917-31922
32059-32060
""")


# ESRI's codes below 37000 whose EPSG code of the same number is another system: Boann reads a bare
# code as the EPSG one, and `crs ESRI:<code>` is refused (outputs.parse_crs)
ESRI_NOT_EPSG = {4812: "GCS_Voirol_Unifie_1960_Paris, in grads"}


def esri_code(code):
    """True for a code Boann reads as ESRI's: from 37000 up (not 900913, which PROJ has as
    EPSG:900913), or one of ESRI_BELOW."""
    if not code:
        return False
    c = int(code)
    return 37000 <= c < 900000 or any(a <= c <= b for a, b in ESRI_BELOW)


# ESRI's projected codes not in metres and geographic codes: from 37000 up, and ESRI_BELOW's
_ESRI_NOT_METRE_TEXT = """
26761-26765 26788-26790 32059-32060
65061-65062 102041 102064 102068-102069 102118-102121 102217 102219-102220 102378-102379 102381
102389-102398 102445-102447 102459-102468 102500-102519 102525-102529 102589 102599-102600
102604 102629-102646 102648-102700 102704-102705 102707-102730 102733-102761 102763 102766
102901-102950 102970 102974 102990-102992 102995-102996 103003-103008 103012-103014 103016
103018 103022-103024 103027-103028 103032-103034 103037-103038 103041-103042 103045-103046
103049-103050 103052 103054 103056 103059-103060 103063-103064 103069 103072-103073
103077-103079 103083-103085 103088-103089 103094 103096 103100-103102 103104 103106
103110-103112 103117-103120 103122 103125-103126 103129-103130 103133-103134 103137-103138
103140 103142 103144 103146 103149-103150 103152 103158-103162 103166-103171 103173
103176-103177 103180-103181 103184-103185 103189-103191 103196-103199 103225-103227
103230-103231 103238-103243 103247-103249 103251 103253 103257-103259 103262-103263
103267-103269 103272-103273 103276-103277 103280-103281 103284-103285 103287 103289 103291
103294-103295 103298-103299 103376 103379-103380 103384-103386 103390-103392 103395-103396
103400-103471 103473 103475 103479-103481 103483 103485 103489-103491 103496-103499 103501
103504-103505 103508-103509 103512-103513 103515 103517 103519 103521 103524-103525 103527
103544-103548 103552-103557 103561-103562 103565-103566 103569-103570 103574-103576
103581-103583 103585 103587-103588 103590-103591 103593-103594 103695 103700-103793
103891-103897 103900-103971 103978 103980 103982 103986-103987 103989
"""
_ESRI_GEOGRAPHIC_TEXT = """
4305 37000-37008 37201-37208 37211-37235 37237-37243 37245-37247 37249-37255 37257 37259-37260 104000
104009-104028 104030-104033 104047-104050 104100-104145 104179-104186 104199 104220-104221
104223 104248 104256-104261 104286-104287 104304-104305 104602 104613 104644-104648 104653
104664 104693 104696-104697 104700-104786 104800-104879 104896-104999
"""

NOT_METRE = _ranges(_NOT_METRE_TEXT + _ESRI_NOT_METRE_TEXT)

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
GEOGRAPHIC = _ranges(_GEOGRAPHIC_TEXT + _ESRI_GEOGRAPHIC_TEXT)


def epsg_geographic(code):
    """True for a geographic EPSG or ESRI code (coordinates in degrees)."""
    if code is None:
        return False
    c = int(code)
    return any(a <= c <= b for a, b in GEOGRAPHIC)


def epsg_not_metre(code):
    """True for a projected EPSG or ESRI code of the lists (its axes are not metres)."""
    if code is None:
        return False
    c = int(code)
    return any(a <= c <= b for a, b in NOT_METRE)


_UNIT_RE = re.compile(r'\b(?:LENGTHUNIT|UNIT)\s*\[\s*"([^"]*)"\s*(?:,\s*([-+0-9.eE]+))?', re.I)
_ANGLE_WORDS = ("degree", "radian", "grad", "gon", "arc")
_PROJECTED_RE = re.compile(r"\b(?:DERIVEDPROJCRS|PROJ(?:CS|CRS|ECTEDCRS))\s*\[", re.I)
# searched, not anchored: COMPD_CS / COMPOUNDCRS / BOUNDCRS wrap the geographic system
_GEOGRAPHIC_RE = re.compile(r"\b(?:GEOGCS|GEOGCRS|GEODCRS|GEOGRAPHICCRS|GEODETICCRS)\s*\[", re.I)
_VERTICAL_RE = re.compile(r"\bVERT(?:_CS|CS|CRS|ICALCRS)\s*\[", re.I)
_LOCAL_RE = re.compile(r"\b(?:LOCAL_CS|ENGCRS|ENGINEERINGCRS)\s*\[", re.I)
_METHOD_RE = re.compile(r'\b(?:PROJECTION|METHOD)\s*\[\s*"([^"]*)"', re.I)
# a vertical system GDAL reaches through the ellipsoid (a geoid model, a bound or an ellipsoidal
# VERTCS): a target cannot simply keep its datum
_BOUND_TAIL_RE = re.compile(r"\b(?:TARGETCRS|ABRIDGEDTRANSFORMATION)\s*\[", re.I)
_ELLIPSOIDAL_RE = re.compile(r"\b(?:SPHEROID|ELLIPSOID|EXTENSION)\s*\[|geoidgrids", re.I)
_DATUMS = (("NAVD88", ("navd88", "navd1988", "northamericanverticaldatum1988")),
           ("NGVD29", ("ngvd29", "ngvd1929", "nationalgeodeticverticaldatum1929")))
# Mercator and Plate Carree: a grid metre is a ground metre only along the standard parallel
# (Web Mercator, EPSG:3857, at 47-49 N: about 0.67 m). Every EPSG and ESRI code for the Earth
# that PROJ 9.4's database gives a Mercator or Equidistant Cylindrical method (deprecated ones
# too; not transverse or oblique Mercator), and the ESRI codes defined by WKT alone (Web
# Mercator, Plate Carree): 24 EPSG and 24 ESRI. ARC System zones 9 and 18 are polar, so not here;
# nor are ESRI:103881 and 103885, for the Moon and Mars.
_NOT_GROUND_CODES = dict(
    [(c, "Mercator") for c in (3857, 3785, 900913, 102100, 102113, 3395, 3832, 3349, 3994, 3752,
                               3388, 5641, 3000, 3001, 3002, 5329, 5330, 5331, 2934, 21100, 25700,
                               54004, 53004)]
    + [(c, "Plate Carree") for c in (4087, 4088, 3786, 32662, 32663, 54001, 54002, 53001, 53002)
       + tuple(c for c in range(102421, 102438) if c != 102429)])
# Compound EPSG codes (a horizontal and a vertical system) whose horizontal part the lists above
# stop, from the same registry (Boann 14.1.0; none there has its horizontal part in metres and its
# heights in feet): code:horizontal code:height unit (m metre, f foot, u US survey foot) and
# vertical datum (N NAVD88, G NGVD29, - another). A compound code in metres passes, as does one
# newer than the list.
_COMPOUND_TEXT = """
5498:4269:mN 5499:4152:mN 5500:4759:mN 5628:4619:m- 5942:10875:m- 6144:10875:m- 6349:6318:mN
6649:4617:m- 6696:4612:m- 6697:6668:m- 6700:4301:m- 6871:3857:m- 6893:3395:m- 6917:4757:m-
7400:4807:m- 7404:4124:m- 7406:4267:uG 7407:32037:uG 7408:4289:m- 7409:4258:m- 7410:4134:m-
7414:4301:m- 7423:4258:m- 8349:4747:m- 8350:4747:m- 8360:4258:m- 8700:2222:fN 8701:2223:fN
8702:2224:fN 8703:2251:fN 8704:2252:fN 8705:2253:fN 8706:2256:fN 8707:2265:fN 8708:2266:fN
8709:2269:fN 8710:2270:fN 8711:2273:fN 8712:3433:uN 8713:3434:uN 8714:2225:uN 8715:2226:uN
8716:2227:uN 8717:2228:uN 8718:2229:uN 8719:2230:uN 8720:2231:uN 8721:2232:uN 8722:2233:uN
8723:2234:uN 8724:2235:uN 8725:2238:uN 8726:2236:uN 8727:2237:uN 8728:2239:uN 8729:2240:uN
8730:2241:uN 8731:2242:uN 8732:2243:uN 8733:3435:uN 8734:3436:uN 8735:2965:uN 8736:2966:uN
8737:3417:uN 8738:3418:uN 8739:3419:uN 8740:3420:uN 8741:2246:uN 8742:2247:uN 8743:3451:uN
8744:3452:uN 8745:26847:uN 8746:26848:uN 8747:2248:uN 8748:2249:uN 8749:2250:uN 8750:26849:uN
8751:26850:uN 8752:26851:uN 8753:2254:uN 8754:2255:uN 8755:26852:uN 8756:3421:uN 8757:3422:uN
8758:3423:uN 8759:3437:uN 8760:3424:uN 8761:2257:uN 8762:2258:uN 8763:2259:uN 8764:2260:uN
8765:2261:uN 8766:2262:uN 8767:2263:uN 8768:2264:uN 8769:3734:uN 8770:3735:uN 8771:2267:uN
8772:2268:uN 8773:2271:uN 8774:2272:uN 8775:3438:uN 8776:4457:uN 8777:3455:uN 8778:2274:uN
8779:2275:uN 8780:2276:uN 8781:2277:uN 8782:2278:uN 8783:2279:uN 8784:3560:uN 8785:3566:uN
8786:3567:uN 8787:5646:uN 8788:2283:uN 8789:2284:uN 8790:2285:uN 8791:2286:uN 8792:26853:uN
8793:26854:uN 8794:2287:uN 8795:2288:uN 8796:2289:uN 8797:3736:uN 8798:3737:uN 8799:3738:uN
8800:3739:uN 9286:4258:m- 9289:4258:m- 9290:4258:m- 9422:4258:m- 9423:4258:m- 9424:4258:m-
9425:4258:m- 9426:4258:m- 9427:4258:m- 9428:4258:m- 9429:4258:m- 9430:4258:m- 9449:4258:m-
9450:4258:m- 9452:4258:m- 9462:7844:m- 9463:7844:m- 9464:4283:m- 9500:4258:m- 9501:4312:m-
9502:6135:f- 9503:6135:f- 9504:6135:f- 9505:4258:m- 9506:4258:m- 9507:4258:m- 9508:4258:m-
9509:4258:m- 9510:4081:m- 9511:4081:m- 9512:4081:m- 9513:4081:m- 9514:4081:m- 9515:4081:m-
9516:4081:m- 9517:7886:m- 9518:4326:m- 9519:5593:m- 9520:9333:m- 9521:5340:m- 9522:6318:m-
9523:6318:m- 9524:6325:m- 9525:6325:m- 9526:6322:m- 9527:4167:m- 9528:4167:m- 9529:9470:m-
9530:4624:m- 9531:5489:m- 9532:5489:m- 9533:5489:m- 9534:5489:m- 9535:5489:m- 9536:5489:m-
9537:5489:m- 9538:9777:m- 9539:9777:m- 9540:4749:m- 9541:4463:m- 9542:4558:m- 9543:8998:m-
9544:8252:m- 9656:9702:m- 9657:9702:m- 9705:4326:m- 9707:4326:m- 9723:4258:m- 9724:4258:m-
9725:4258:m- 9785:9782:m- 9883:10875:m- 9907:4258:m- 9924:4258:m- 9948:4659:m- 9949:5324:m-
9950:8086:m- 10156:4258:m- 10157:4258:m- 10245:4765:m- 10293:10284:m- 10318:10312:m-
10355:4258:m- 10356:4258:m- 10357:4258:m- 10365:4737:m- 10486:4258:m- 10487:4258:m-
10488:4258:m- 10507:9782:m- 10545:4258:m- 10553:4258:m- 10554:4258:m- 10555:4258:m-
10556:4258:m- 10643:10636:m- 10644:10639:m- 10651:4747:m- 10652:4747:m- 10659:9067:m-
10679:4258:m- 10686:4765:m- 10691:10690:m- 10692:10690:m- 10741:10736:m- 10742:10739:m-
10765:10762:m- 10826:4661:m- 10839:10305:m- 10865:6311:m- 10904:10898:m- 10920:10910:m-
11000:10875:m- 11158:10671:m- 20001:10875:m- 20037:8246:m- 20038:8240:m- 20043:9470:m-
"""
_HEIGHT_UNITS = {"m": ("metre", 1.0), "f": ("foot", 0.3048),
                 "u": ("US survey foot", 0.3048006096012192)}
_DATUM_TAGS = {"N": "NAVD88", "G": "NGVD29", "-": ""}
COMPOUND = dict((int(c), (int(h), _HEIGHT_UNITS[v[0]], _DATUM_TAGS[v[1]]))
                for c, h, v in (e.split(":") for e in _COMPOUND_TEXT.split()))
# the old ArcInfo .prj written beside ASCII grids: keyword lines, no WKT. A number for Units or
# Zunits is units per metre (3.2808 is the foot), as GDAL reads it.
_ARC_PROJECTION_RE = re.compile(r"^\s*Projection\s+(\S+)", re.I | re.M)
_ARC_UNITS_RE = re.compile(r"^\s*Units\s+(\S+)", re.I | re.M)
_ARC_ZUNITS_RE = re.compile(r"^\s*Zunits\s+(\S+)", re.I | re.M)
# keyed on the Units / Zunits word with separators and case removed (FOOT_US, US-FEET, Foot_US
# -> footus, usfeet, footus): GDAL's own ESRI reader turns only FEET and a number into a non-metre
# factor and reads every other word as the metre, so Boann recognises the spellings itself and an
# unrecognised word stops (arcinfo_problem) rather than running as metres.
_ARC_WORDS = {
    # the metre
    "meters": 1.0, "meter": 1.0, "metres": 1.0, "metre": 1.0, "m": 1.0,
    # the international foot
    "feet": 0.3048, "foot": 0.3048, "ft": 0.3048, "intlfoot": 0.3048, "footintl": 0.3048,
    "internationalfoot": 0.3048, "footinternational": 0.3048,
    # the US survey foot (1200/3937 m)
    "footus": 0.3048006096012192, "usfoot": 0.3048006096012192, "usft": 0.3048006096012192,
    "usfeet": 0.3048006096012192, "ussurveyfoot": 0.3048006096012192,
    "ussurveyfeet": 0.3048006096012192, "surveyfoot": 0.3048006096012192,
    "footussurvey": 0.3048006096012192,
    # other named feet ArcGIS / EPSG use
    "footclarke": 0.3047972654, "clarkefoot": 0.3047972654, "footsears": 0.30479947,
    "footindian": 0.30479951, "footgoldcoast": 0.3047997101815088,
    # other length units
    "kilometers": 1000.0, "kilometres": 1000.0, "kilometer": 1000.0, "kilometre": 1000.0,
    "km": 1000.0, "decimeters": 0.1, "decimetres": 0.1, "dm": 0.1,
    "centimeters": 0.01, "centimetres": 0.01, "cm": 0.01,
    "millimeters": 0.001, "millimetres": 0.001, "mm": 0.001,
    "yards": 0.9144, "yard": 0.9144, "miles": 1609.344, "mile": 1609.344,
    "inches": 0.0254, "inch": 0.0254, "links": 0.201168, "link": 0.201168,
    "chains": 20.1168, "chain": 20.1168, "nauticalmiles": 1852.0, "nauticalmile": 1852.0,
}
_ARC_ANGLES = ("dd", "dms", "ds", "radians", "seconds", "degrees", "grads", "grad", "gradians",
               "gon", "gons")


def _object(wkt, start):
    """The WKT object that starts at `start`, up to its own closing bracket (quoted text skipped)."""
    depth, quoted = 0, False
    for i in range(start, len(wkt)):
        ch = wkt[i]
        if ch == '"':
            quoted = not quoted
        elif not quoted and ch in "[(":
            depth += 1
        elif not quoted and ch in "])":
            depth -= 1
            if depth == 0:
                return wkt[start:i + 1]
    return wkt[start:]


def _length_units(text):
    out = []
    for name, factor in _UNIT_RE.findall(text):
        if any(a in name.lower() for a in _ANGLE_WORDS):
            continue
        by_name = _ARC_WORDS.get(re.sub(r"[^a-z0-9]", "", name.lower()))
        f = None
        if factor:
            try:
                f = float(factor)
            except ValueError:
                f = None
        # A unit whose NAME is a known non-metre spelling is that unit even when the written factor
        # claims the metre (1.0) or is absent: a feet grid read as metres is a 3.28x error, and a
        # foot name with a metre or missing factor is self-contradictory WKT that GDAL never writes.
        # The metre and unknown names keep the written factor, so a correct metre unit is unchanged.
        if by_name is not None and by_name != 1.0 and (f is None or f == 1.0):
            f = by_name
        if f is None:
            continue
        out.append((name, f))
    return out


_TARGET_NOISE_RE = re.compile(r"\b(?:TARGETCRS|ABRIDGEDTRANSFORMATION)\s*\[", re.I)
# sub-objects of a projected, vertical or local system that carry their OWN LENGTHUNIT but do not
# set the system's axis unit: the base geographic system (its ellipsoid is in metres), and the map
# projection's conversion / parameters (a false easting's unit). Removing them leaves the axis
# unit, whatever order the WKT writes it in.
_UNIT_NOISE_RE = re.compile(
    r"\b(?:CONVERSION|PARAMETER|METHOD|PROJECTION|BASEGEOGCRS|BASEGEODCRS|BASEPROJCRS|"
    r"GEOGCS|GEOGCRS|GEODCRS|GEODETICCRS|GEOGRAPHICCRS)\s*\[", re.I)


def _source_crs(wkt):
    """The WKT with every BOUNDCRS hub cut out: its TARGETCRS (the CRS a datum shift reaches
    toward, never the data's own system) and its ABRIDGEDTRANSFORMATION, at any nesting depth. The
    data lives in a bound system's SOURCECRS, so cutting only the hub leaves the real horizontal and
    vertical parts for the readers, whatever wraps them -- a bound system that is the whole WKT, one
    nested as a COMPOUNDCRS's vertical member (the NAVD88 geoid-grid form), or one two levels deep.
    A metre TARGETCRS used to be read in place of a feet or degree SOURCECRS in every one of those,
    and a stray byte before a top-level BOUNDCRS defeated the earlier anchored unwrap."""
    w = wkt or ""
    kept, i = [], 0
    for m in _TARGET_NOISE_RE.finditer(w):
        if m.start() < i:                       # inside a hub already cut out
            continue
        kept.append(w[i:m.start()])
        i = m.start() + len(_object(w, m.start()))
    kept.append(w[i:])
    return "".join(kept)


def _axis_length_units(obj):
    """_length_units of a projected / vertical / local object's own axes: the sub-objects that
    carry a base system's or a projection's own LENGTHUNIT are cut out first, so a PARAMETER or
    ELLIPSOID metre cannot stand in for a foot axis whatever order the WKT writes them in."""
    kept, i = [], 0
    for m in _UNIT_NOISE_RE.finditer(obj):
        if m.start() < i:                       # inside a sub-object already cut out
            continue
        kept.append(obj[i:m.start()])
        i = m.start() + len(_object(obj, m.start()))
    kept.append(obj[i:])
    return _length_units("".join(kept))


def _axis_unit(units):
    """The axis unit of a projected / vertical / local object, from _axis_length_units' list: the
    first non-metre length unit, else the last. A system can carry a metre LENGTHUNIT at the CS
    level (or any metre unit the axes do not use) AFTER its foot axes, outside the PARAMETER /
    CONVERSION / base sub-objects _axis_length_units cuts; `units[-1]` alone would then read that
    trailing metre and run a feet grid. A real metre system has only metre units, so the last is
    returned; a known non-metre NAME with a metre or absent factor is already its true factor here
    (see _length_units), so it is caught as non-metre too."""
    for name, factor in units:
        if abs(factor - 1.0) > 1e-4:
            return (name, factor)
    return units[-1] if units else None


def wkt_geographic(wkt):
    """True when the WKT's horizontal system is geographic: no projected system in it, and a
    geographic one that comes before any vertical one (a compound or bound system wraps it)."""
    w = _source_crs(wkt or "")
    if _PROJECTED_RE.search(w):
        return False
    g, v = _GEOGRAPHIC_RE.search(w), _VERTICAL_RE.search(w)
    return bool(g) and (v is None or g.start() < v.start())


def wkt_linear_unit(wkt):
    """(name, metres per unit) of a projected WKT's horizontal axes, or None when the text is
    not a projected system or names no unit. WKT 1 (PROJCS ... UNIT) and WKT 2 (PROJCRS ...
    LENGTHUNIT); only the projected object itself is read -- its own axis unit, not a parameter's
    or an ellipsoid's, not a vertical part, and (for a bound system) its source, not its target."""
    w = _source_crs(wkt or "")
    m = _PROJECTED_RE.search(w)
    if not m:
        return None
    units = _axis_length_units(_object(w, m.start()))
    return _axis_unit(units)


_EPSG_ID_RE = re.compile(r'\b(?:AUTHORITY\["EPSG",\s*"?|ID\["EPSG",\s*)(\d{4,6})', re.I)


_COMPOUND_RE = re.compile(r"\s*(?:COMPOUNDCRS|COMPD_CS)\s*\[", re.I)


def _own_epsg(obj):
    """The EPSG AUTHORITY / ID that is the WKT object `obj`'s own (at its top level), or None."""
    depth, quoted, found = 0, False, None
    for i, ch in enumerate(obj):
        if ch == '"':
            quoted = not quoted
        elif not quoted and ch in "[(":
            depth += 1
        elif not quoted and ch in "])":
            depth -= 1
        elif not quoted and depth == 1 and ch in "AIai":
            hit = _EPSG_ID_RE.match(obj, i)
            if hit:
                found = int(hit.group(1))
    return found


def wkt_epsg(wkt):
    """The EPSG code of the WKT's horizontal system: the projected (else geographic) object's
    own AUTHORITY / ID, or None. Not the last authority in the text, which can be a unit's
    (9003), a height system's (5703, 6360) or a bound system's parameter (8611). A compound
    system whose horizontal part carries no code but which has its own (WKT2 gives the parts
    none: EPSG:8813, NAD83 / Missouri East + NAVD88 height) gives the compound's code."""
    w = _source_crs(wkt or "")
    m = _PROJECTED_RE.search(w)
    if m is None and wkt_geographic(w):
        m = _GEOGRAPHIC_RE.search(w)
    found = _own_epsg(_object(w, m.start()) if m else w)
    if found is None and m is not None and _COMPOUND_RE.match(w):
        found = _own_epsg(w)                    # the compound's own, at the text's top level
    return found


def wkt_vertical_unit(wkt):
    """(name, metres per unit) of the heights of a WKT's vertical system, or None. The vertical
    object's own axis unit, not a transformation PARAMETER's (which may be the metre), whatever
    order the WKT writes them in, and the SOURCECRS's vertical part, not a bound system's TARGETCRS
    (whose metre VERTCRS is the datum-shift hub's, never the data's heights)."""
    w = _source_crs(wkt or "")
    v = _VERTICAL_RE.search(w)
    if not v:
        return None
    units = _axis_length_units(_object(w, v.start()))
    return _axis_unit(units)


def wkt_local_unit(wkt):
    """(name, metres per unit) of a local (site) or engineering system that is the WKT's own
    horizontal system, or None."""
    w = _source_crs(wkt or "")
    if _PROJECTED_RE.search(w) or wkt_geographic(w):
        return None
    loc, v = _LOCAL_RE.search(w), _VERTICAL_RE.search(w)
    if loc is None or (v is not None and v.start() < loc.start()):
        return None
    units = _axis_length_units(_object(w, loc.start()))
    return _axis_unit(units)


def wkt_projection_kind(wkt):
    """'Mercator' or 'Plate Carree' when the WKT's projected system is one (not transverse or
    oblique Mercator), else ''."""
    w = _source_crs(wkt or "")
    m = _PROJECTED_RE.search(w)
    method = _METHOD_RE.search(_object(w, m.start())) if m else None
    name = re.sub(r"[^a-z]", "", method.group(1).lower()) if method else ""
    if "mercator" in name and "transverse" not in name and "oblique" not in name:
        return "Mercator"
    if any(k in name for k in ("equirectangular", "equidistantcylindrical", "platecarree")):
        return "Plate Carree"
    return ""


def vertical_datum(wkt):
    """'NAVD88' or 'NGVD29' when the WKT's vertical system is plainly on that datum, else ''
    (none, another datum, or one GDAL reaches through the ellipsoid)."""
    w = wkt or ""
    v = _VERTICAL_RE.search(w)
    if v is None or _BOUND_TAIL_RE.search(w, v.start()):
        return ""
    part = _object(w, v.start())
    if _ELLIPSOIDAL_RE.search(part):
        return ""
    flat = re.sub(r"[^a-z0-9]", "", part.lower())
    for datum, names in _DATUMS:
        if any(n in flat for n in names):
            return datum
    return ""


def is_arcinfo(wkt):
    """True for the old ArcInfo keyword .prj ("Projection ... Units ...")."""
    w = wkt or ""
    return "[" not in w and _ARC_PROJECTION_RE.search(w) is not None


def _arc_factor(value):
    """Metres per unit for an ArcInfo Units / Zunits word or number (3.2808 per metre is the foot,
    as GDAL reads it), or None for a word Boann does not recognise. A number is read before the
    word table, so its decimal point is not stripped by the normalising."""
    v = (value or "").strip()
    try:
        per_metre = float(v)
    except ValueError:
        return _ARC_WORDS.get(re.sub(r"[^a-z0-9]", "", v.lower()))
    return 1.0 / per_metre if per_metre > 0 else None


def arcinfo_problem(text):
    """'' or a phrase for an ArcInfo .prj's horizontal system (degrees, Mercator, a unit)."""
    kind = _ARC_PROJECTION_RE.search(text or "")
    if kind is None:
        return ""
    kind = kind.group(1).lower()
    if kind == "geographic":
        return "is in degrees of longitude and latitude"
    if kind == "mercator":
        return "is a Mercator projection, whose grid metres are ground metres only along its standard parallel"
    units = _ARC_UNITS_RE.search(text)
    if units is None:
        return ""
    word = units.group(1)
    if word.lower() in _ARC_ANGLES:
        return "is in degrees of longitude and latitude"
    f = _arc_factor(word)
    if f is None:
        # GDAL reads an unrecognised Units word as the metre, so a feet grid would run: stop and
        # ask, rather than guess it is metres
        return ("measures in a unit (Units {}) Boann does not recognise as the metre; if the grid "
                "really is in metres, set Units METERS".format(word))
    if abs(f - 1.0) <= 1e-4:
        return ""
    return "measures in a unit of {:.6g} m (Units {})".format(f, word)


def arcinfo_heights(text):
    """(Zunits value, metres per unit) of an ArcInfo .prj's heights when not the metre, else None."""
    z = _ARC_ZUNITS_RE.search(text or "")
    f = _arc_factor(z.group(1)) if z else None
    return (z.group(1), f) if f is not None and abs(f - 1.0) > 1e-4 else None


class _Code(object):
    """An EPSG code alone, as unit_problem reads an outputs.Crs."""
    wkt = None

    def __init__(self, code):
        self.epsg = code

    def __bool__(self):
        return True

    __nonzero__ = __bool__

    @property
    def geographic(self):
        return epsg_geographic(self.epsg)

    def label(self):
        return "EPSG:{}".format(self.epsg)


def unit_problem(crs):
    """'' when the Crs is in metres (or is empty / cannot be judged), else one sentence that
    says what it is in. `crs` is an outputs.Crs (epsg, wkt, geographic, label())."""
    if not crs:
        return ""
    if is_arcinfo(crs.wkt):
        p = arcinfo_problem(crs.wkt)
        if p:
            return "the coordinate system (an ArcInfo .prj) {}".format(p)
        z = arcinfo_heights(crs.wkt)
        if z:
            return ("the ArcInfo .prj gives the heights in a unit of {:.6g} m (Zunits {})"
                    .format(z[1], z[0]))
        return ""
    if not crs.wkt and crs.epsg in COMPOUND:        # judged by its parts
        h, (name, factor), _datum = COMPOUND[crs.epsg]
        p = unit_problem(_Code(h))
        if p:
            return p.replace("(EPSG:{})".format(h), "(EPSG:{}, whose horizontal part is EPSG:{})"
                             .format(crs.epsg, h), 1)
        if abs(factor - 1.0) > 1e-4:
            return ("the vertical part of the coordinate system (EPSG:{}) measures heights in {} "
                    "({:.10g} m)".format(crs.epsg, name, factor))
        return ""
    if crs.geographic:
        return ("the coordinate system ({}) is in degrees of longitude and latitude"
                .format(crs.label()))
    kind = wkt_projection_kind(crs.wkt) if crs.wkt else _NOT_GROUND_CODES.get(crs.epsg, "")
    if kind == "Mercator":
        return ("the coordinate system ({}) is a Mercator projection, whose grid metres are "
                "ground metres only along its standard parallel (for Web Mercator, EPSG:3857, the "
                "equator: at 47-49 degrees north one of its grid metres is about 0.67 m on the "
                "ground)".format(crs.label()))
    if kind:
        return ("the coordinate system ({}) is an equidistant cylindrical (Plate Carree) "
                "projection, whose east-west grid metres are ground metres only along its "
                "standard parallel (with the equator as that parallel, about 0.67 m on the ground "
                "at 47-49 degrees north)".format(crs.label()))
    local = wkt_local_unit(crs.wkt) if crs.wkt else None
    if local is not None and abs(local[1] - 1.0) > 1e-4:
        return ("the coordinate system ({}) is a local (site) system in {} ({:.10g} m)"
                .format(crs.label(), local[0] or "a unit that is not the metre", local[1]))
    unit = wkt_linear_unit(crs.wkt) if crs.wkt else None
    if unit is not None:
        name, factor = unit
        if abs(factor - 1.0) > 1e-4:
            return ("the coordinate system ({}) measures in {} ({:.10g} m)"
                    .format(crs.label(), name or "a unit that is not the metre", factor))
    elif epsg_not_metre(crs.epsg):
        return ("the coordinate system ({}) does not measure in metres (feet, in nearly every such "
                "system)".format(_code(crs.epsg)))
    vert = wkt_vertical_unit(crs.wkt) if crs.wkt else None
    if vert is not None and abs(vert[1] - 1.0) > 1e-4:
        return ("the vertical part of the {}coordinate system measures heights in {} ({:.10g} m)"
                .format("local (site) " if local is not None else "", vert[0], vert[1]))
    return ""


def height_unit(crs):
    """(name, metres per unit) of the heights as a Crs gives them, from its vertical part, an
    ArcInfo .prj's Zunits or a compound EPSG code of COMPOUND, or None when it gives none Boann
    reads (no vertical part, Zunits NO, any other EPSG code alone). Boann 14.1.0."""
    w = crs.wkt if crs else None
    if not w:
        return COMPOUND[crs.epsg][1] if crs and crs.epsg in COMPOUND else None
    if is_arcinfo(w):
        z = _ARC_ZUNITS_RE.search(w)
        f = _arc_factor(z.group(1)) if z else None
        if f is None:
            return None
        return "Zunits {}".format(z.group(1)), f
    return wkt_vertical_unit(w)


def _code(code):
    """A code as gdalwarp takes it: an ESRI code (esri_code) as ESRI:<code>, the rest as
    EPSG:<code>."""
    return ("ESRI:{}" if esri_code(code) else "EPSG:{}").format(code)


def _datum(crs):
    """'NAVD88', 'NGVD29' or '' for the Crs's vertical system (vertical_datum, or COMPOUND)."""
    if crs is None:
        return ""
    if crs.wkt:
        return vertical_datum(crs.wkt)
    return COMPOUND[crs.epsg][2] if crs.epsg in COMPOUND else ""


def _key_source(crs, source):
    """What to name with gdalwarp -s_srs for a WKT the deck's crs key gives (a bare code is
    named in stop_message)."""
    if source and source != "crs key":
        return source                                   # the file the crs key names
    return "<the crs key's WKT, saved to a file>"


def _xy_not_metre(problem, crs):
    """True when the case's horizontal axes are in a unit that is not the metre: as the problem
    says, or, for a system stopped for another reason (Mercator, Plate Carree), as it reads."""
    if ("measures in " in problem or "does not measure in metres" in problem
            or "local (site) system in" in problem):
        return True
    w = crs.wkt if crs else None
    if w and is_arcinfo(w):
        u = _ARC_UNITS_RE.search(w)
        f = _arc_factor(u.group(1)) if u else None
        return f is not None and abs(f - 1.0) > 1e-4
    if w:
        u = wkt_local_unit(w) or wkt_linear_unit(w)
        return u is not None and abs(u[1] - 1.0) > 1e-4
    if crs and crs.epsg:
        return epsg_not_metre(COMPOUND[crs.epsg][0] if crs.epsg in COMPOUND else crs.epsg)
    return False


def _deck_notes(problem, route, crs, declared):
    """What the route does to what the deck declares in feet (`declared`: "z", "xy")."""
    notes = ""
    then = " Then set {0}_units metres in the deck ([domain] {0}_units in a TOML case). "
    if "z" in declared:
        h = height_unit(crs)
        once = ("multiply them once by 0.3048 (US survey feet: 0.3048006), keeping floating "
                "point")
        if h is not None and abs(h[1] - 1.0) > 1e-4:
            say = ("The deck also declares z_units feet, and the coordinate system gives the "
                   "heights in a unit of {:.6g} m ({}) too: ".format(h[1], h[0] or "unnamed"))
            if route == "general" and _datum(crs):
                say += ("the reprojection above, keeping {} in metres, converts them, so do "
                        "not multiply them as well.".format(_datum(crs)))
            elif route == "general":
                say += ("the reprojection above, with -novshift, does not convert them, so "
                        "{}, as above.".format(once))
            else:
                say += "no reprojection converts them here, so {}, as above.".format(once)
        elif h is not None:
            say = ("The deck also declares z_units feet, but the coordinate system gives the "
                   "heights in metres, so the route above does not convert them (on the same "
                   "vertical datum in metres, or with -novshift, it leaves them as they are). "
                   "If they are in feet, {} (before or after reprojecting), and the coordinate "
                   "system's vertical part was wrong; if they are in metres, the declaration "
                   "was.".format(once))
        else:   # no vertical part, Zunits NO, or a code alone (a 3D geographic one has a height
                # axis in metres, which Boann does not read; its route adds -novshift)
            say = ("The deck also declares z_units feet, and Boann reads no unit for the "
                   "heights from the coordinate system, so the route above does not convert "
                   "them: {}.".format(once))
        notes += say + then.format("z")
    if "xy" in declared:
        if _xy_not_metre(problem, crs):
            notes += ("The deck also declares xy_units feet, and the coordinate system is not "
                      "in metres either: once the grid is reprojected or rescaled as above, its "
                      "cells are in metres." + then.format("xy"))
        else:
            notes += ("The deck also declares xy_units feet, but the coordinate system's "
                      "horizontal axes are not in feet. If the grid's cells really are in feet, "
                      "that coordinate system is wrong: reproject the grid from the system it "
                      "is really in instead (gdalwarp -s_srs that system, for example "
                      "EPSG:2265); if they are not, the declaration was wrong."
                      + then.format("xy"))
    return notes


def stop_message(problem, source=None, crs=None, key=False, declared=()):
    """The whole message of the stop, for the command line. Each route was followed with GDAL
    3.8 / PROJ 9.4, with and without an NGVD29-to-NAVD88 grid or a geoid model installed.
    Boann 14.1.0: `crs` is the case's outputs.Crs; `key` says it came from the deck's crs key,
    which `boann run` reads before any .prj beside the DEM (so gdalwarp is told the key's system
    and the key is changed after); `declared` holds the axes, "z" and "xy", the deck's z_units /
    xy_units declare in feet, and a note says what the route does to them, so following the
    stops converts heights in feet once."""
    where = " (from {})".format(source) if source else ""
    head = ("{}{}. Boann computes in metres: the DEM's cell size and heights, depths, the "
            "Manning grid and every length in the case are read as metres, so this grid would "
            "run and give a wrong flood. ".format(problem, where))
    tail = ("If the grid really is in metres and only the label is wrong, correct the crs key or "
            "the .prj beside the DEM.")
    multiply = ("multiply heights in feet by 0.3048 (US survey feet: 0.3048006), keeping "
                "floating point (for example gdal_calc.py --type=Float32)")
    if "local (site) coordinate system" in problem:     # a local system in metres, heights in feet
        route = "local"
        body = ("A local (site) system cannot be reprojected: no transformation links it "
                "to a map projection. Its grid is in metres, so convert only the heights: "
                "{}; then give the grid a .prj whose heights are in metres, or none. "
                .format(multiply))
    elif "local (site) system" in problem:
        route = "local"
        body = ("A local (site) system cannot be reprojected: no transformation links it "
                "to a map projection. Rescale the grid instead: multiply xllcorner, "
                "yllcorner and cellsize in its header by the metres per unit, and {}; then "
                "give it a .prj with the site system in metres, or none. ".format(multiply))
    elif "ArcInfo .prj" in problem:
        route = "arcinfo"
        zf = None                                       # the .prj's Zunits, metres per unit
        if crs is not None and crs.wkt:
            z = _ARC_ZUNITS_RE.search(crs.wkt)
            zf = _arc_factor(z.group(1)) if z else None
        heights_metre = zf is not None and abs(zf - 1.0) <= 1e-4
        body = ("GDAL reads an ArcInfo .prj only as dem.prj beside dem.asc, and not at all "
                "when it is saved with a byte-order mark (save it without one: with the mark, "
                "the gdalwarp below only relabels the grid). "
                + ("Copy the file the crs key names there first (gdalwarp does not read the "
                   "deck, cannot read an ArcInfo file through -s_srs, and with no .prj beside "
                   "the DEM only relabels the grid). " if key else "") +
                "It takes only FEET, METERS or a number as its Units (change FT or FOOT to "
                "FEET; GDAL reads any other foot spelling, such as FOOT_US or US-FEET, as the "
                "metre, so change it to FEET too, and for a unit that is not a foot, such as "
                "KILOMETERS, LINKS or CHAINS, rescale the grid by hand -- multiply xllcorner, "
                "yllcorner and cellsize in its header by the metres per unit -- or give it a "
                "correct metre .prj). It never reads Zunits. Reproject the DEM to a metre system "
                "with gdalwarp -t_srs EPSG:26914 -ot Float32 -tr 10 10 (no -s_srs)")
        if heights_metre:
            body += (". Its Zunits is METERS, so the heights are already in metres: leave them "
                     "and the .prj's Zunits line as they are. ")
        else:
            body += (", and {}; then set Zunits to METERS or remove the .prj's Zunits line. "
                     .format(multiply))
    else:
        route = "general"
        bare = bool(key and crs is not None and crs.epsg and not crs.wkt)
        # GDAL reads a deprecated code as its replacement unless told not to (Boann 14.1.0):
        # EPSG:6871 (Pseudo-Mercator + EGM2008) as EPSG:6893 (World Mercator), 21 km off at 47.5 N,
        # and EPSG:7408 (Amersfoort degrees + NAP) as EPSG:7415 (RD New metres). A WKT is read as
        # it is written
        why = (" (--config OSR_USE_NON_DEPRECATED NO keeps GDAL from reading a deprecated code as "
               "its replacement, which can be another system)") if bare else ""
        if bare and crs.epsg not in COMPOUND:
            # a code that stops has no vertical datum to keep (a projected system of the lists,
            # or a geographic one): with a geoid model installed, a compound target would make
            # GDAL shift the heights from the ellipsoid, and a 3D geographic code (EPSG:4957)
            # makes GDAL move them to the target's datum unless given -novshift. A compound code
            # keeps its datum, below
            name = None
            body = ("Reproject the DEM to a metre system first, naming the crs key's system "
                    "with -s_srs (gdalwarp does not read the deck). This code has no vertical "
                    "datum to keep, so give the target none and add -novshift, and GDAL leaves "
                    "the heights as they are: for example gdalwarp --config "
                    "OSR_USE_NON_DEPRECATED NO -s_srs {} -t_srs EPSG:26914 -novshift -ot Float32 "
                    "-tr 10 10{}; then {}. ".format(_code(crs.epsg), why, multiply))
        elif bare:
            name = ("Reproject the DEM to a metre system first, naming the crs key's system "
                    "with -s_srs (gdalwarp does not read the deck). Keep its vertical datum")
            src = "--config OSR_USE_NON_DEPRECATED NO -s_srs " + _code(crs.epsg)
        elif key:
            name = ("Reproject the DEM to a metre system first, naming the crs key's system "
                    "with -s_srs (gdalwarp does not read the deck, and GDAL does not read a file "
                    "saved with a byte-order mark: save it without one). Keep its vertical datum")
            src = "-s_srs " + _key_source(crs, source)
        else:
            name = ("Reproject the DEM to a metre system first, naming its .prj with -s_srs: "
                    "GDAL's ASCII-grid driver reads only dem.prj in WKT1/ESRI form, and neither "
                    "reads a .prj saved with a byte-order mark (save it without one). Keep the "
                    ".prj's vertical datum")
            src = "-s_srs <the .prj>"
        if name is not None:
            body = (name + " in the target, in metres, and GDAL 3.4 or later converts "
                    "heights in feet as it reprojects (do not convert them again): for example "
                    "gdalwarp {} -t_srs EPSG:26914+5703 -ot Float32 -tr 10 10 for NAVD88, "
                    "or EPSG:26914+7968 for NGVD29{}. For any other vertical CRS, or none, use "
                    "-t_srs EPSG:26914 -novshift (a 3D geographic system has none, and GDAL "
                    "moves its heights to the target's datum without -novshift); then {}. "
                    "If only the heights are in feet, multiplying them and giving the grid a "
                    ".prj with a metre vertical CRS is enough. ".format(src, why, multiply))
    if key:
        body += ("The deck's crs key gives this system ([domain] crs in a TOML case), and "
                 "`boann run` reads it before any .prj beside the DEM: once the grid is "
                 "converted, " + (
                     "set the key to the site system as it then is, in metres (its WKT, or a "
                     "file holding it), or remove it. " if route == "local" else
                     "set the key to the system gdalwarp wrote (for example crs EPSG:26914) "
                     "or remove it. "))
    return head + body + _deck_notes(problem, route, crs, declared) + tail
