"""
Checks of src/ro_cases.py (the RO cases: loaded, or created on demand).

    - config.json against the case table: older files without the newer settings
      are accepted, different settings are refused; every case saved in SAVE_FP
      matches the table
    - ensure_case: runs a case only if needed (run_case is replaced by a stub
      that writes empty files), also after files or the whole scratch folder
      are purged
    - run_season_experiments: an experiment older than the case's fits is
      simulated again
    - the code moved here from ro_sensitivity/ reproduces the saved ac1
      results: fits, alpha, and the simulations of two windows. The other
      windows use the same code and are covered by the full check:
    - get_case_effects and get_season_effects (the outline's RO figures) equal
      the numbers of robustness.py (its cache in CACHE_FP) and of season_R.py
      and season_split.py (their tables)
    - get_cloud_alpha (the outline's cloud figure) equals xro_fit_robustness.py's
      cached fits for ac1; with one fit per calendar month (published), its
      split of low cloud's change into k and beta is the product rule's
    - full check (about 10 minutes, only with RUN_SLOW=1): run_case("ac1") and
      ac1's early seasonal experiments, every file against the saved one
    - ac1_alphaTc's alpha equals alpha_on_T.py's "T, lag 0" fit (its cache in
      CACHE_FP): two implementations of least squares on T, T^2, T^3 with
      1 harmonic and a flat constant
    - get_experiment_fits with ref_year (late_baseline.py): the default is the
      1870 baseline, and with ref_year=2010 on ac1's windows from 2010, R's and
      R_o's experiments keep their 2010 coefficients in 2080 while the other
      parts keep changing

Run with the repo's environment (envs/) and DATA_FP, SAVE_FP and CACHE_FP set; the checks
against saved results are skipped if those aren't there (they're on scratch).
"""

import json
import os

import numpy as np
import pytest
import xarray as xr

import src.ro
import src.ro_cases

## the real results folder, read before any test replaces SAVE_FP
SAVED_DIR = f"{os.environ['SAVE_FP']}/ro_sensitivity"

## robustness.py's cached statistics and effects, one file per case
ROBUSTNESS_DIR = f"{os.environ['CACHE_FP']}/ro_sensitivity/robustness"

## alpha_on_T.py's cached alpha, every way of fitting it, for ac1's data
ALPHA_ON_T_PATH = f"{os.environ['CACHE_FP']}/alpha_on_T/alpha.nc"

## xro_fit_robustness.py's cached fits of the cloud feedback
CLOUD_FITS_PATH = f"{os.environ['CACHE_FP']}/cloud_feedback/xro_fit_robustness.nc"

## skip the comparisons with ac1 if its saved results are gone
needs_ac1 = pytest.mark.skipif(
    not os.path.exists(f"{SAVED_DIR}/ac1/config.json"), reason="no saved ac1 results"
)


@pytest.fixture
def empty_folders(tmp_path, monkeypatch):
    """
    Point SAVE_FP and CACHE_FP to empty temporary folders.

    Args:
        - tmp_path (pathlib.Path): pytest's temporary folder
        - monkeypatch (pytest.MonkeyPatch): undoes the changes after the test

    Returns:
        - tmp_path (pathlib.Path): the folder, with SAVE_FP in "results" and
          CACHE_FP in "cache"
    """

    ## new environment variables for this test only
    monkeypatch.setenv("SAVE_FP", str(tmp_path / "results"))
    monkeypatch.setenv("CACHE_FP", str(tmp_path / "cache"))

    return tmp_path


@pytest.fixture
def stub_run(monkeypatch):
    """
    Replace run_case by a stub that writes a case's files without computing.

    Args:
        - monkeypatch (pytest.MonkeyPatch): undoes the change after the test

    Returns:
        - runs (list of str): the cases run so far, filled by the stub
    """

    ## the stub notes each call here
    runs = []

    def write_empty_files(tag):
        """
        Write every file of a case: the settings, and the rest empty.

        Args:
            - tag (str): the case

        Returns:
            - None
        """

        ## empty files for all that's missing
        case_dir = src.ro_cases.make_case_dir(tag)
        for name in src.ro_cases.get_missing_files(tag):
            open(f"{case_dir}/{name}", "w").close()

        ## the settings
        with open(f"{case_dir}/config.json", "w") as f:
            json.dump(src.ro_cases.get_config(src.ro_cases.CASES[tag]), f)
        runs.append(tag)

    ## used by ensure_case instead of the real one
    monkeypatch.setattr(src.ro_cases, "run_case", write_empty_files)

    return runs


def test_old_config_is_accepted():
    """A config without the newer settings gets their old behavior (PUBLISHED)."""

    ## ac1's config as saved on Nov 22, before these settings existed
    case = src.ro_cases.CASES["ac1"]
    saved = src.ro_cases.get_config(case)
    for name in ["alpha_split", "mld", "sw_penetration", "t_source", "no_T3"]:
        del saved[name]

    ## the same case; but not one that uses a newer setting
    assert src.ro_cases.get_config_differences(saved, case) == {}
    differences = src.ro_cases.get_config_differences(
        saved, src.ro_cases.CASES["ac1_t50"]
    )
    assert differences == {"t_source": ("sst", "ml50")}


def test_saved_cases_match_the_table():
    """Every case saved in SAVE_FP has its current settings and all its files."""

    ## check each case that has been run
    n_saved = 0
    for tag, case in src.ro_cases.CASES.items():
        path = f"{SAVED_DIR}/{tag}/config.json"
        if os.path.exists(path):
            with open(path) as f:
                saved = json.load(f)

            ## no difference in settings, no missing file
            assert src.ro_cases.get_config_differences(saved, case) == {}, tag
            assert src.ro_cases.get_missing_files(tag) == [], tag
            n_saved += 1
        else:
            pass

    ## nothing to check if scratch was purged
    if n_saved == 0:
        pytest.skip("no saved cases")
    else:
        pass


def test_ensure_case_runs_only_if_needed(empty_folders, stub_run):
    """Creates a new case (on scratch, linked), reuses it, reruns on request."""

    ## a new case: run once, in CACHE_FP with a link in SAVE_FP
    case_dir = src.ro_cases.ensure_case("ac1")
    assert stub_run == ["ac1"]

    ## where it is
    assert os.path.islink(case_dir)
    assert os.path.realpath(case_dir) == str(
        (empty_folders / "cache" / "ro_sensitivity" / "ac1").resolve()
    )

    ## again: the saved results are used, unless recompute
    src.ro_cases.ensure_case("ac1")
    assert stub_run == ["ac1"]

    ## on request: run again
    src.ro_cases.ensure_case("ac1", recompute=True)
    assert stub_run == ["ac1", "ac1"]


def test_ensure_case_after_a_purge(empty_folders, stub_run):
    """Reruns if one file, or the folder the link points to, was deleted."""

    ## one simulation deleted
    case_dir = src.ro_cases.ensure_case("ac1")
    os.remove(f"{case_dir}/sims_Ro.nc")

    ## it runs again
    src.ro_cases.ensure_case("ac1")
    assert stub_run == ["ac1", "ac1"]

    ## the whole scratch folder gone: the link is left pointing to nothing
    os.rename(os.path.realpath(case_dir), empty_folders / "purged")

    ## it runs again, into the same scratch folder
    src.ro_cases.ensure_case("ac1")
    assert stub_run == ["ac1", "ac1", "ac1"]
    assert src.ro_cases.get_missing_files("ac1") == []


def test_ensure_case_stops_on_other_settings(empty_folders, stub_run, monkeypatch):
    """An error, and no rerun, if the case's settings changed since it was saved."""

    ## save ac1, then change its lag in the table
    src.ro_cases.ensure_case("ac1")
    changed = dict(src.ro_cases.CASES["ac1"], taus=3)
    monkeypatch.setitem(src.ro_cases.CASES, "ac1", changed)

    ## the error names the setting
    with pytest.raises(ValueError, match="taus"):
        src.ro_cases.ensure_case("ac1")
    assert stub_run == ["ac1"]


def test_month_sets():
    """16 sets: the running windows (wrapping past December) and longer ones."""

    ## number of sets, and one that wraps
    month_sets = src.ro_cases.MONTH_SETS
    assert len(month_sets) == 16
    assert month_sets["NDJ"] == [11, 12, 1]

    ## complementary halves
    assert sorted(month_sets["Jun-Dec"] + month_sets["Jan-May"]) == month_sets["all"]


@needs_ac1
def test_fits_and_alpha_equal_saved():
    """load_ro_data, the fit and fit_case_alpha give ac1's saved fits and alpha."""

    ## ac1's settings, data and fits
    case = src.ro_cases.CASES["ac1"]
    model, fit_kwargs, _ = src.ro_cases.get_case_model(case)

    ## refit from CESM2's indices
    data, T_scale = src.ro.load_ro_data(
        remove_median=case["remove_median"], h_by_month=case["h_by_month"]
    )
    fits = src.ro.fit_over_time(
        data[src.ro.VARNAMES], model, fit_kwargs, fit_noise=case["fit_noise"]
    )

    ## the operators and the noise against the saved fits
    saved = xr.open_dataset(f"{SAVED_DIR}/ac1/fits.nc")
    for name in ["Lac", "NROT_Lac", "xi_stdac", "xi_covac"]:
        np.testing.assert_allclose(fits[name], saved[name], rtol=1e-8, atol=1e-10)

    ## the net flux's alpha against the saved one
    Q = src.ro.load_ro_flux_data(
        T_scale,
        flux_types=["nhf"],
        H=src.ro_cases.H_ML,
        remove_median=case["remove_median"],
    )

    ## fitted as ac1's settings say (XRO's fit)
    alpha = src.ro_cases.fit_case_alpha(case, data, Q["nhf"], cycle=fits["cycle"])
    saved = xr.open_dataset(f"{SAVED_DIR}/ac1/alpha.nc")["nhf"]
    xr.testing.assert_allclose(alpha, saved, rtol=1e-8, atol=1e-10)


@needs_ac1
def test_simulations_equal_saved():
    """ac1's control, R_o and seasonal R_o (ASO) simulations in two windows."""

    ## ac1's fits and parts in 1870 and 2010, and its settings
    years = [1870, 2010]
    case = src.ro_cases.CASES["ac1"]
    model, _, sim_kwargs = src.ro_cases.get_case_model(case)

    ## the saved fits, and R, R_o and -alpha from them
    fits, parts = src.ro_cases.load_parts("ac1")
    fits = fits.sel(year=years)

    ## alpha by flux, as run_case passes it
    alpha = xr.open_dataset(f"{SAVED_DIR}/ac1/alpha.nc").sel(year=years)

    ## the control's initial condition
    data = xr.open_dataset(f"{SAVED_DIR}/ac1/data.nc")
    X0 = data[src.ro.VARNAMES].isel(year=0, member=0, time=0)

    ## parameters: control, R_o's change removed, and removed in ASO only
    fits_exp = src.ro_cases.get_experiment_fits(case, fits, alpha)
    fits_season = src.ro_cases.get_season_fits(
        fits, parts["Ro"].sel(year=years), "Ro", ref_year=1870
    )

    ## saved file -> the parameters it was simulated with
    runs = {
        "ac1/sims_ctrl.nc": fits,
        "ac1/sims_Ro.nc": fits_exp["Ro"],
        "ac1_seasonsplit_early/sims_Ro_ASO.nc": fits_season["Ro_ASO"],
    }

    ## T of each against the saved file (float32)
    for name, fits_run in runs.items():
        sims = src.ro.simulate_over_time(model, fits_run, X0, sim_kwargs=sim_kwargs)
        saved = xr.open_dataset(f"{SAVED_DIR}/{name}").sel(year=years)
        np.testing.assert_allclose(
            sims["T_3"].transpose(*saved["T_3"].dims),
            saved["T_3"],
            rtol=1e-4,
            atol=1e-5,
            err_msg=name,
        )


@needs_ac1
def test_season_experiment_older_than_fits_is_redone(empty_folders, monkeypatch):
    """Saved seasonal experiments are kept, unless the case was run after them."""

    ## ac1's saved results as this test's case, through links to its files
    case_dir = src.ro_cases.make_case_dir("ac1")
    for name in os.listdir(f"{SAVED_DIR}/ac1"):
        os.symlink(f"{SAVED_DIR}/ac1/{name}", f"{case_dir}/{name}")

    ## one month set, and a stub that counts simulations
    monkeypatch.setattr(src.ro_cases, "MONTH_SETS", {"ASO": [8, 9, 10]})
    calls = []

    def simulate_nothing(model, fits, X0, sim_kwargs):
        """
        Stand-in for src.ro.simulate_over_time: zeros, and one more call noted.

        Args:
            - model, fits, X0, sim_kwargs: as the real function

        Returns:
            - sims (xr.Dataset): T_3 = 0 in each window
        """

        ## the windows it was asked for
        calls.append(list(fits["year"].values))

        return xr.Dataset(dict(T_3=xr.zeros_like(fits["year"], dtype=float)))

    ## R in ASO, early period: simulated once, in 1870-2010 only, then kept
    monkeypatch.setattr(src.ro, "simulate_over_time", simulate_nothing)
    src.ro_cases.run_season_experiments("ac1", "early", part_names=["R"])
    src.ro_cases.run_season_experiments("ac1", "early", part_names=["R"])

    ## one simulation in the two calls
    assert len(calls) == 1
    assert (calls[0][0], calls[0][-1]) == (1870, 2010)

    ## date the saved experiment before ac1's fits (2000-01-01): redone
    path = f"{src.ro_cases.get_case_dir('ac1_seasonR_early')}/sims_ASO.nc"
    os.utime(path, (946684800, 946684800))

    ## one more simulation
    src.ro_cases.run_season_experiments("ac1", "early", part_names=["R"])
    assert len(calls) == 2


@needs_ac1
@pytest.mark.skipif(
    not os.path.exists(f"{ROBUSTNESS_DIR}/ac1.nc"), reason="no robustness.py cache"
)
def test_case_effects_equal_robustness():
    """ac1's effects and CESM2's change equal robustness.py's, in every window."""

    ## this module's effects, and robustness.py's
    effects = src.ro_cases.get_case_effects("ac1")
    saved = src.ro.effects_from_dataset(xr.open_dataset(f"{ROBUSTNESS_DIR}/ac1.nc"))

    ## each experiment and the control's change, every statistic
    assert len(saved) == 10
    for name in saved:
        for stat in src.ro.EFFECT_STATS:
            np.testing.assert_allclose(
                effects[name][stat], saved[name][stat], atol=1e-6, err_msg=name
            )

    ## CESM2's change since 1870
    cesm2 = xr.open_dataset(f"{ROBUSTNESS_DIR}/CESM2.nc")["stat_skew"]
    change = cesm2 - cesm2.sel(year=1870)
    np.testing.assert_allclose(effects["cesm2"]["skew"], change, atol=1e-6)

    ## each split and its leftover add up to the line that is split
    for whole, parts in [
        ("ctrl", ["R", "other_terms", "left_terms"]),
        ("R", ["Ro", "alpha_nhf", "left_R"]),
        ("alpha_nhf", ["alpha_fsns", "other_fluxes", "left_alpha"]),
    ]:
        total = effects[parts[0]] + effects[parts[1]] + effects[parts[2]]
        xr.testing.assert_allclose(total, effects[whole])


@needs_ac1
def test_F2_and_eps_add_up_to_their_joint_effect():
    """
    ac1's F2 and eps removed one at a time (get_other_term_effects) give about
    the effect of removing both (run_case's F2_eps) in the windows up to 2030,
    while the RO's changes are small. Later the terms interact: the mismatch in
    the variance grows smoothly to 0.07 K^2 in 2080, as in the other splits.
    """

    ## effects of each, and of both
    effects = src.ro_cases.get_other_term_effects("ac1")
    total = effects["F2"] + effects["eps"]

    ## within 0.01 (K^2, and skewness), against 0.7 for the control's change
    for stat in src.ro.EFFECT_STATS:
        gap = abs(total[stat] - effects["F2_eps"][stat])
        assert float(gap.sel(year=slice(None, 2030)).max()) < 0.01, stat

    ## and they aren't zero: the experiments do change something
    assert float(abs(effects["eps"]["total"]).max()) > 0.03


@needs_ac1
@pytest.mark.parametrize("period", ["early", "late"])
def test_season_effects_equal_season_split(period):
    """ac1's seasonal effects equal season_split.py's table (3 decimals)."""

    ## this module's effects and standard errors
    effects, ses = src.ro_cases.get_season_effects("ac1", period)
    suffix = src.ro.PERIODS[period]["suffix"]

    ## the table's rows: "<part>_<month set> <statistic> <effect> <se>"
    n_compared = 0
    with open(f"{SAVED_DIR}/season_split_effects{suffix}.txt") as f:
        lines = f.readlines()
    for line in lines:
        words = line.split() + [""]
        part_name, _, set_name = words[0].partition("_")

        ## only the month sets (the table also has single terms in ASO, a
        ## header and checks)
        if set_name in src.ro_cases.MONTH_SETS:
            entry = dict(part=part_name, month_set=set_name)
            value = float(effects[words[1]].sel(entry))
            error = float(ses[words[1]].sel(entry))

            ## equal to the table's rounding
            assert abs(value - float(words[2])) < 6e-4, words
            assert abs(error - float(words[3])) < 6e-4, words
            n_compared += 1
        else:
            pass

    ## R_o and alpha in 16 month sets, R in 14, each with 4 statistics
    assert n_compared == (16 + 16 + 14) * 4


@needs_ac1
@pytest.mark.skipif(
    not os.path.exists(CLOUD_FITS_PATH), reason="no xro_fit_robustness.py cache"
)
def test_cloud_alpha_equals_xro_fit_robustness():
    """ac1's alpha* and its parts equal xro_fit_robustness.py's, every window and month."""

    ## this module's, per kelvin
    alpha = src.ro_cases.get_cloud_alpha("ac1")

    ## the script's XRO fits, cached for non-dimensional T
    saved = xr.open_dataset(CLOUD_FITS_PATH).sel(fit="xro", param=src.ro.R_PARAMS)
    T_scale = xr.open_dataset(f"{SAVED_DIR}/ac1/data.nc").attrs["T_scale"]

    ## each part, each power of T (converted to per kelvin)
    for name in ["total", "cldlow", "cldmed", "cldhgh", "resid"]:
        for n, param in enumerate(src.ro.R_PARAMS):
            np.testing.assert_allclose(
                alpha[name].sel(param=param),
                saved[f"part_{name}"].sel(param=param) / T_scale**n,
                atol=1e-6,
                err_msg=f"{name} {param}",
            )

    ## in the reference window, the k-only and beta-only fits are low cloud's own
    for name in ["low_k", "low_beta"]:
        gap = abs(alpha[name] - alpha["cldlow"]).sel(year=src.ro_cases.REF_YEAR)
        assert float(gap.max()) < 1e-10, name


@pytest.mark.skipif(
    not os.path.exists(f"{SAVED_DIR}/published/config.json"),
    reason="no saved published results",
)
def test_low_cloud_split_is_the_product_rule():
    """
    With one fit per calendar month (the published case), low cloud's alpha* is
    k times the clouds' response. So with k alone changing it is REF_YEAR's
    alpha* times k / k(REF_YEAR), and with the response alone changing it is
    each window's alpha* times k(REF_YEAR) / k: known answers for both fits.
    """

    ## the fits, and k, dims (year, cycle)
    alpha = src.ro_cases.get_cloud_alpha("published")
    _, k = src.ro_cases.get_cloud_sensitivity()

    ## low cloud's k, and its ratio
    k_low = k.sel(predictor="cldlow", drop=True).rename(month="cycle")
    ratio = k_low / k_low.sel(year=src.ro_cases.REF_YEAR)

    ## the fits' cycle coordinate in place of the month numbers
    ratio = ratio.assign_coords(cycle=alpha["cycle"].values)

    ## k alone
    expected_k = alpha["cldlow"].sel(year=src.ro_cases.REF_YEAR, drop=True) * ratio
    xr.testing.assert_allclose(
        alpha["low_k"], expected_k.transpose(*alpha["low_k"].dims), atol=1e-8
    )

    ## the response alone
    expected_beta = alpha["cldlow"] / ratio
    xr.testing.assert_allclose(
        alpha["low_beta"], expected_beta.transpose(*alpha["low_beta"].dims), atol=1e-8
    )

    ## not trivially: k changes
    assert float(abs(ratio - 1).max()) > 0.05


@needs_ac1
@pytest.mark.skipif(
    os.environ.get("RUN_SLOW") != "1", reason="about 10 minutes: set RUN_SLOW=1"
)
def test_full_rerun_equals_saved(empty_folders):
    """run_case and the early seasonal experiments, every file against ac1's."""

    ## everything again, in temporary folders
    src.ro_cases.run_case("ac1")
    src.ro_cases.run_season_experiments("ac1", "early")

    ## compare each netCDF file made with the saved one
    n_compared = 0
    for folder in ["ac1", "ac1_seasonR_early", "ac1_seasonsplit_early"]:
        new_dir = src.ro_cases.get_case_dir(folder)
        for name in sorted(os.listdir(new_dir)):
            if name.endswith(".nc"):
                new = xr.open_dataset(f"{new_dir}/{name}")
                saved = xr.open_dataset(f"{SAVED_DIR}/{folder}/{name}")

                ## the largest difference in any variable, printed with -s
                gap = 0.0
                for v in saved.data_vars:
                    if np.issubdtype(saved[v].dtype, np.number):
                        gap = max(gap, float(abs(new[v] - saved[v]).max()))
                    else:
                        pass
                print(f"{folder}/{name}: largest difference {gap:.1e}", flush=True)

                ## equal to roundoff
                xr.testing.assert_allclose(new, saved, rtol=1e-4, atol=1e-5)
                n_compared += 1
            else:
                pass

    ## ac1: 4 files and 10 simulations; seasonal: 16 (R) and 36 (R_o, alpha)
    assert n_compared == 14 + 16 + 36


@pytest.mark.skipif(
    not (
        os.path.exists(f"{SAVED_DIR}/ac1_alphaTc/config.json")
        and os.path.exists(ALPHA_ON_T_PATH)
    ),
    reason="no saved ac1_alphaTc or no alpha_on_T cache",
)
def test_alphaTc_equals_alpha_on_T():
    """
    ac1_alphaTc's alpha (src.ro.fit_alpha_harmonic with a constant) equals the
    "T, lag 0" fit of alpha_on_T.py, for every flux, window, month and
    coefficient. Both fit the same data (ac1's), so they should agree to
    rounding.
    """

    ## the case's alpha, one variable per flux -> dims (flux, year, cycle, param)
    case_alpha = xr.open_dataset(f"{SAVED_DIR}/ac1_alphaTc/alpha.nc")
    case_alpha = case_alpha.to_dataarray("flux")

    ## alpha_on_T's fit, without the h term (NaN for this fit)
    other = xr.open_dataarray(ALPHA_ON_T_PATH).sel(fit="T, lag 0", drop=True)
    other = other.sel(param=list(src.ro.R_PARAMS))

    ## align (same coordinates) and compare (yr^-1)
    case_alpha, other = xr.align(case_alpha, other, join="exact")
    np.testing.assert_allclose(case_alpha.values, other.values, atol=1e-8)


@needs_ac1
def test_experiment_fits_ref_year():
    """
    get_experiment_fits: without ref_year, the experiments keep the 1870 values
    (as run_case's saved ones); with ref_year=2010, on ac1's windows from 2010,
    the R experiment's R and the R_o experiment's R_o in 2080 equal their 2010
    values, the R_o experiment's alpha still changes, and every experiment
    equals the control in 2010.
    """

    ## ac1's saved fits and alpha (one variable per flux)
    case = src.ro_cases.CASES["ac1"]
    fits = xr.open_dataset(f"{SAVED_DIR}/ac1/fits.nc").load()
    alpha = xr.open_dataset(f"{SAVED_DIR}/ac1/alpha.nc").load()

    ## default baseline (1870): the experiments' parameters
    fixed = src.ro_cases.get_experiment_fits(case, fits, alpha)

    ## R in 2080 is R's 1870 value
    R_exp = src.ro.get_R_coefs(fixed["R"])
    R_ctrl = src.ro.get_R_coefs(fits)
    xr.testing.assert_allclose(
        R_exp.sel(year=2080, drop=True), R_ctrl.sel(year=1870, drop=True)
    )

    ## the windows from 2010 only
    fits_late = fits.sel(year=slice(2010, 2080))
    alpha_late = alpha.sel(year=slice(2010, 2080))

    ## the experiments with the 2010 baseline
    fixed = src.ro_cases.get_experiment_fits(case, fits_late, alpha_late, 2010)

    ## R's experiment: R in 2080 is R's 2010 value
    R_exp = src.ro.get_R_coefs(fixed["R"])
    xr.testing.assert_allclose(
        R_exp.sel(year=2080, drop=True), R_ctrl.sel(year=2010, drop=True)
    )

    ## R_o's experiment: R_o = R + alpha (net flux), in each window
    alpha_R = alpha["nhf"].sel(param=src.ro.R_PARAMS)
    Ro_exp = src.ro.get_R_coefs(fixed["Ro"]) + alpha_R
    Ro_ctrl = R_ctrl + alpha_R

    ## in 2080 it is R_o's 2010 value
    xr.testing.assert_allclose(
        Ro_exp.sel(year=2080, drop=True), Ro_ctrl.sel(year=2010, drop=True)
    )

    ## ... while alpha's change since 2010 is kept: the R_o experiment's R in
    ## 2080 differs from R's 2010 value by alpha's change (yr^-1)
    change = np.abs(
        R_exp.sel(year=2080, drop=True)
        - src.ro.get_R_coefs(fixed["Ro"]).sel(year=2080, drop=True)
    )
    assert float(change.max()) > 1e-3

    ## every experiment equals the control in 2010 (nothing removed yet)
    for name, fits_exp in fixed.items():
        for var in ["Lac", "NROT_Lac", "xi_stdac"]:
            xr.testing.assert_allclose(
                fits_exp[var].sel(year=2010, drop=True),
                fits[var].sel(year=2010, drop=True),
            )
