"""Paper dataset groups and the explicitly selected 40-dataset experiment."""

UEA30 = (
    "ArticularyWordRecognition",
    "AtrialFibrillation",
    "BasicMotions",
    "CharacterTrajectories",
    "Cricket",
    "DuckDuckGeese",
    "EigenWorms",
    "Epilepsy",
    "EthanolConcentration",
    "ERing",
    "FaceDetection",
    "HandMovementDirection",
    "Handwriting",
    "Heartbeat",
    "JapaneseVowels",
    "Libras",
    "LSST",
    "InsectWingbeat",
    "MotorImagery",
    "NATOPS",
    "PenDigits",
    "PEMS-SF",
    "PhonemeSpectra",
    "RacketSports",
    "SelfRegulationSCP1",
    "SelfRegulationSCP2",
    "SpokenArabicDigits",
    "StandWalkJump",
    "UWaveGestureLibrary",
)

UEA26 = tuple(
    name
    for name in UEA30
    if name not in {"CharacterTrajectories", "DuckDuckGeese", "EigenWorms", "ERing"}
)

UCR85 = (
    "Adiac",
    "ArrowHead",
    "Beef",
    "BeetleFly",
    "BirdChicken",
    "Car",
    "CBF",
    "ChlorineConcentration",
    "CinCECGTorso",
    "Coffee",
    "Computers",
    "CricketX",
    "CricketY",
    "CricketZ",
    "DiatomSizeReduction",
    "DistalPhalanxOutlineAgeGroup",
    "DistalPhalanxOutlineCorrect",
    "DistalPhalanxTW",
    "Earthquakes",
    "ECG200",
    "ECG5000",
    "ECGFiveDays",
    "ElectricDevices",
    "FaceAll",
    "FaceFour",
    "FacesUCR",
    "FiftyWords",
    "Fish",
    "FordA",
    "FordB",
    "GunPoint",
    "Ham",
    "HandOutlines",
    "Haptics",
    "Herring",
    "InlineSkate",
    "InsectWingbeatSound",
    "ItalyPowerDemand",
    "LargeKitchenAppliances",
    "Lightning2",
    "Lightning7",
    "Mallat",
    "Meat",
    "MedicalImages",
    "MiddlePhalanxOutlineAgeGroup",
    "MiddlePhalanxOutlineCorrect",
    "MiddlePhalanxTW",
    "MoteStrain",
    "NonInvasiveFetalECGThorax1",
    "NonInvasiveFetalECGThorax2",
    "OliveOil",
    "OSULeaf",
    "PhalangesOutlinesCorrect",
    "Phoneme",
    "Plane",
    "ProximalPhalanxOutlineAgeGroup",
    "ProximalPhalanxOutlineCorrect",
    "ProximalPhalanxTW",
    "RefrigerationDevices",
    "ScreenType",
    "ShapeletSim",
    "ShapesAll",
    "SmallKitchenAppliances",
    "SonyAIBORobotSurface1",
    "SonyAIBORobotSurface2",
    "StarLightCurves",
    "Strawberry",
    "SwedishLeaf",
    "Symbols",
    "SyntheticControl",
    "ToeSegmentation1",
    "ToeSegmentation2",
    "Trace",
    "TwoLeadECG",
    "TwoPatterns",
    "UWaveGestureLibraryAll",
    "UWaveGestureLibraryX",
    "UWaveGestureLibraryY",
    "UWaveGestureLibraryZ",
    "Wafer",
    "Wine",
    "WordSynonyms",
    "Worms",
    "WormsTwoClass",
    "Yoga",
)

ANALYSIS10 = (
    "EthanolConcentration",
    "FaceDetection",
    "Handwriting",
    "Heartbeat",
    "JapaneseVowels",
    "SelfRegulationSCP1",
    "SelfRegulationSCP2",
    "SpokenArabicDigits",
    "UWaveGestureLibrary",
    "PEMS-SF",
)

UEA10 = ANALYSIS10
# This is a project selection, not a separate 30-dataset benchmark in the paper.
UCR30 = UCR85[:30]
SELECTED40 = UEA10 + UCR30
FIC_UNI8 = (
    "UWaveGestureLibrary",
    "Heartbeat",
    "FaceAll",
    "MiddlePhalanxOutlineAgeGroup",
    "MiddlePhalanxTW",
    "DistalPhalanxOutlineAgeGroup",
    "DistalPhalanxTW",
    "ProximalPhalanxTW",
)

SUITES = {
    "fic_uni8": FIC_UNI8,
    "selected8": FIC_UNI8,
    "uea10": UEA10,
    "ucr30": UCR30,
    "selected40": SELECTED40,
    "uea26": UEA26,
    "uea30": UEA30,
    "ucr85": UCR85,
    "analysis10": ANALYSIS10,
    "all": UEA26 + UCR85,
    "full": UEA30 + UCR85,
    "smoke": ("BasicMotions", "Coffee"),
}


def _key(value: str) -> str:
    return "".join(c.lower() for c in value if c.isalnum())


def resolve_dataset(name: str, archive: str = "auto") -> tuple[str, str]:
    """Resolve case/underscore aliases without confusing UEA PhonemeSpectra with UCR Phoneme."""
    archive = archive.upper()
    if archive not in {"AUTO", "UEA", "UCR"}:
        raise ValueError("archive must be auto, UEA or UCR")
    candidates = (("UEA", UEA30), ("UCR", UCR85))
    for group, names in candidates:
        if archive not in {"AUTO", group}:
            continue
        for candidate in names:
            if _key(name) == _key(candidate):
                return candidate, group
    raise ValueError(f"Unknown {archive} dataset {name!r}; use one of the catalog names.")


def get_datasets(selection: str | list[str] | tuple[str, ...]) -> list[str]:
    """Expand a suite, comma-separated names, or a list; preserve order and remove duplicates."""
    items = selection.split(",") if isinstance(selection, str) else selection
    result = []
    for item in items:
        item = item.strip()
        names = SUITES.get(item.lower())
        if names is None:
            names = (resolve_dataset(item)[0],)
        for name in names:
            if name not in result:
                result.append(name)
    return result
