from scripts.live_run import _aggregate_metrics


def test_live_run_aggregation_preserves_truncation_and_trim_signals():
    result = _aggregate_metrics({
        "pitch": [{
            "calls": [
                {
                    "estimated_input_tokens": 900,
                    "output_tokens_used": 2_048,
                    "prompt_trimmed": True,
                    "truncated": True,
                    "provider_attempts": [
                        {"finish_reason": "max_tokens"}
                    ],
                },
                {
                    "estimated_input_tokens": 700,
                    "output_tokens_used": 800,
                    "prompt_trimmed": False,
                    "truncated": False,
                    "provider_attempts": [
                        {"finish_reason": "tool_use"}
                    ],
                },
            ],
            "max_output_tokens": 8_000,
        }]
    })

    assert result["pitch"]["prompt_trimmed"] is True
    assert result["pitch"]["truncated"] is True
    assert result["pitch"]["estimated_input_tokens"] == 1_600
    assert result["pitch"]["output_tokens_used"] == 2_848
