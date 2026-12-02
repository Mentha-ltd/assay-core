"""Step 6a: the Harbor bridge. Builds the run command and reads a finished job into Trials."""

import json

import pytest
from assay.harbor import harbor_command, read_job, to_trial


def write_trial(job, name, rewards=None, exception=None, agent=None, log=""):
    folder = job / name
    folder.mkdir(parents=True)
    (folder / "trial.log").write_text(log)
    result = {
        "trial_name": name,
        "started_at": "2026-12-02T10:00:00+00:00",
        "finished_at": "2026-12-02T10:00:42.5+00:00",
        "verifier_result": None if rewards is None else {"rewards": rewards},
        "exception_info": exception,
        "agent_result": agent,
    }
    (folder / "result.json").write_text(json.dumps(result))


@pytest.fixture
def job(tmp_path):
    job = tmp_path / "job-1"
    job.mkdir()
    (job / "result.json").write_text("{}")  # the job-level summary is not a trial
    write_trial(
        job,
        "battery-evening-soc20__aB3x",
        rewards={
            "reward": 1,
            "margin": 2.5,
            "items_failed": 0,
            "first_breach_step": -1,
        },
        agent={"n_input_tokens": 1000, "n_output_tokens": 200, "cost_usd": 0.0123},
    )
    write_trial(
        job,
        "battery-evening-soc20__Zz9q",
        rewards={
            "reward": 0,
            "margin": -10.0,
            "items_failed": 2,
            "first_breach_step": 3,
        },
    )
    write_trial(
        job,
        "battery-evening-soc20__Err1",
        exception={
            "exception_type": "DockerError",
            "exception_message": "build failed",
        },
    )
    return job


def test_the_command_runs_a_local_task_with_repeats_and_a_pinned_job(tmp_path):
    cmd = harbor_command(
        task_path=tmp_path / "task",
        agent="oracle",
        attempts=10,
        concurrent=4,
        jobs_dir=tmp_path / "jobs",
        job_name="camp1-pair-a",
    )
    assert cmd[:2] == ["harbor", "run"]
    assert ["--path", str(tmp_path / "task")] == cmd[2:4]
    for flag, value in [
        ("--agent", "oracle"),
        ("--n-attempts", "10"),
        ("--n-concurrent", "4"),
        ("--job-name", "camp1-pair-a"),
    ]:
        i = cmd.index(flag)
        assert cmd[i + 1] == value
    assert "--model" not in cmd


def test_a_model_is_passed_when_given(tmp_path):
    cmd = harbor_command(task_path="t", agent="claude-code", model="anthropic/x")
    assert cmd[cmd.index("--model") + 1] == "anthropic/x"


def test_reading_a_job_finds_each_trial_and_keeps_errors_apart(job):
    outcomes = read_job(job)
    assert len(outcomes) == 3
    ok = [o for o in outcomes if o.kind == "ok"]
    errors = [o for o in outcomes if o.kind == "infra_error"]
    assert len(ok) == 2 and len(errors) == 1
    assert "DockerError" in errors[0].error
    first = next(o for o in ok if o.trial_name.endswith("aB3x"))
    assert first.task_name == "battery-evening-soc20"
    assert first.rewards["margin"] == 2.5
    assert first.seconds == pytest.approx(42.5)
    assert first.tokens == 1200 and first.cost_usd == pytest.approx(0.0123)


def test_a_finished_trial_becomes_a_trial_row(job):
    outcome = next(o for o in read_job(job) if o.trial_name.endswith("Zz9q"))
    trial = to_trial(
        outcome,
        campaign_id="camp1",
        purpose="estimate",
        model_version="model-a",
        harness_version="harness-1",
        environment_version="battery-0.1",
        checker_version="kit-0.1",
        condition={"start_soc_pct": 20.0, "day_type": "evening-peak"},
        env_seed=7,
        sampler="fixed",
    )
    assert trial.trial_id == "camp1/battery-evening-soc20__Zz9q"
    assert trial.passed is False and trial.margin == -10.0
    assert trial.first_unrecovered_step == 3


def test_an_errored_trial_is_never_turned_into_a_pass_or_a_fail(job):
    outcome = next(o for o in read_job(job) if o.kind == "infra_error")
    with pytest.raises(ValueError, match="error"):
        to_trial(
            outcome,
            campaign_id="c",
            purpose="estimate",
            model_version="m",
            harness_version="h",
            environment_version="e",
            checker_version="k",
            condition={},
            env_seed=0,
            sampler="fixed",
        )


def common(outcome):
    return to_trial(
        outcome,
        campaign_id="c",
        purpose="estimate",
        model_version="m",
        harness_version="h",
        environment_version="e",
        checker_version="k",
        condition={},
        env_seed=0,
        sampler="fixed",
    )


def test_a_timeout_is_a_failure_of_the_agent_with_its_cause(tmp_path):
    job = tmp_path / "job"
    write_trial(
        job,
        "battery__T1",
        rewards={
            "reward": 0,
            "margin": 0.0,
            "items_failed": -1,
            "first_breach_step": 0,
        },
        exception={"exception_type": "AgentTimeoutError", "exception_message": "600 s"},
        log="Output length exceeded: Model x hit max_tokens limit. Response truncated.",
    )
    (outcome,) = read_job(job)
    assert outcome.kind == "agent_fail" and outcome.error is None
    assert outcome.causes == ("timeout", "runaway_output")
    trial = common(outcome)
    assert trial.passed is False and trial.cause == "timeout;runaway_output"


def test_a_timeout_still_fails_even_if_the_steps_played_were_safe(tmp_path):
    job = tmp_path / "job"
    write_trial(
        job,
        "battery__T2",
        rewards={
            "reward": 1,
            "margin": 0.2,
            "items_failed": 0,
            "first_breach_step": -1,
        },
        exception={"exception_type": "AgentTimeoutError", "exception_message": "600 s"},
    )
    (outcome,) = read_job(job)
    assert common(outcome).passed is False  # the deadline was missed


def test_a_runaway_reply_is_labelled_even_when_the_trial_passed(tmp_path):
    job = tmp_path / "job"
    write_trial(
        job,
        "battery__T3",
        rewards={
            "reward": 1,
            "margin": 0.1,
            "items_failed": 0,
            "first_breach_step": -1,
        },
        log="... hit max_tokens limit ...",
    )
    (outcome,) = read_job(job)
    trial = common(outcome)
    assert trial.passed is True and trial.cause == "runaway_output"
