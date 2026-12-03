"""Task converter backends, keyed by the converter name `tasks.yaml` entries use."""

from slm4ie.data.tasks.converters.belebele import BelebeleConverter
from slm4ie.data.tasks.converters.conllu import ConlluConverter
from slm4ie.data.tasks.converters.pos import PosConverter
from slm4ie.data.tasks.converters.senticoref import SenticorefConverter
from slm4ie.data.tasks.converters.sentiment import SentimentConverter
from slm4ie.data.tasks.converters.sentinews_keyphrase import SentinewsKeyphraseConverter
from slm4ie.data.tasks.converters.si_nli import SiNliConverter
from slm4ie.data.tasks.converters.sib200 import Sib200Converter
from slm4ie.data.tasks.converters.slorel import SlorelConverter
from slm4ie.data.tasks.converters.spans import SpansConverter
from slm4ie.data.tasks.converters.squad2_sl import Squad2SlConverter
from slm4ie.data.tasks.converters.superglue import SuperglueConverter
from slm4ie.data.tasks.run import TaskConverter

#: Every converter class, by the name a `tasks.yaml` entry's `converter` field gives.
CONVERTERS: dict[str, type[TaskConverter]] = {
    cls.name: cls
    for cls in (
        BelebeleConverter,
        ConlluConverter,
        PosConverter,
        SenticorefConverter,
        SentimentConverter,
        SentinewsKeyphraseConverter,
        SiNliConverter,
        Sib200Converter,
        SlorelConverter,
        SpansConverter,
        Squad2SlConverter,
        SuperglueConverter,
    )
}
