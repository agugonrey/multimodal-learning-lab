import numpy as np
import pandas as pd
import pytest
from multimodal_lab.stability import cohort, simulated, project, permutations, compare


def test_patient_matching():
    meta = pd.DataFrame(dict(sample_id=['s1','s2'], patient_id=['p','q'], cancer=['a','a']))
    x = pd.DataFrame({'gene':[2,1]}, index=['s2','s1'])
    assert cohort([x,x], meta)[0][0].gene.tolist() == [1,2]
    with pytest.raises(ValueError):
        cohort([x,x], meta.assign(patient_id='p'))


def test_no_whitening_or_cross_half_fitting():
    views, labels = simulated()
    a, b = np.arange(200), np.arange(200,400)
    first = project(views, a, b, 12, 0)[0][0]
    assert np.ptp(first.var(0)) > .1
    views[0].iloc[b] *= 100
    np.testing.assert_allclose(first, project(views, a, b, 12, 0)[0][0])
    for order in permutations(labels, 7, 10):
        np.testing.assert_array_equal(labels[order], labels)
        assert len(set(order)) == len(labels)


def test_planted_negative_association():
    scores, pairs = compare(*simulated(), ['Ridge'], [42], 12, 1, 5)
    assert scores.excess.iloc[0] > .5
    assert len(pairs) >= 9
    assert (pairs[['r_A','r_B']] < 0).all().all()
