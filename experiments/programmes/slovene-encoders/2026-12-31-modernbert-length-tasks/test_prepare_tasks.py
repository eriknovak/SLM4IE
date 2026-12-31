"""Check that the grammar tasks keep exactly the same syntactic words."""

from prepare_tasks import read_treebank


def test_keeps_punctuation_and_skips_multiword_headers_and_empty_nodes(tmp_path):
    path = tmp_path / "mini.conllu"
    path.write_text(
        "# newdoc id = doc\n# sent_id = sent\n"
        "1-2\tab\t_\t_\t_\t_\t_\t_\t_\t_\n"
        "1\ta\t_\tNOUN\t_\t_\t2\tnsubj:pass\t_\t_\n"
        "2\tb\t_\tVERB\t_\t_\t0\troot\t_\t_\n"
        "2.1\tc\t_\tVERB\t_\t_\t_\t_\t_\t_\n"
        "3\t.\t_\tPUNCT\t_\t_\t2\tpunct\t_\t_\n"
    )
    assert read_treebank(path) == [
        dict(
            id="sent",
            document="doc",
            words=["a", "b", "."],
            tags=["NOUN", "VERB", "PUNCT"],
            heads=[2, 0, 2],
            relations=["nsubj", "root", "punct"],
        )
    ]
