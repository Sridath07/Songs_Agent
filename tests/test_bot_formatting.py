"""Tests for URL extraction, override parsing, HTML/plain message formatting, and error mapping."""

from __future__ import annotations

from bot.formatting import (
    DiskSpaceError,
    extract_first_youtube_url,
    extract_url_and_lyrics,
    extract_youtube_video_id,
    format_caption_only_html,
    format_hashtags_only_html,
    format_timeframe_message,
    format_user_error,
    parse_overrides,
)
from core.ffmpeg_utils import FFmpegError, JobCancelledError
from core.youtube_clipper import (
    AgeRestrictedError,
    GeoBlockedError,
    LiveStreamError,
    NetworkAccessError,
    NoUsableStreamError,
    OutdatedYtDlpError,
    PrivateVideoError,
    VideoTooLongError,
    VideoUnavailableError,
)


def test_extract_youtube_urls_variants() -> None:
    cases = [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=45", "https://youtu.be/dQw4w9WgXcQ?t=45", "dQw4w9WgXcQ"),
        ("https://music.youtube.com/watch?v=AbCdEf12345&feature=share", "https://music.youtube.com/watch?v=AbCdEf12345&feature=share", "AbCdEf12345"),
        ("https://m.youtube.com/watch?v=XyZ98765432", "https://m.youtube.com/watch?v=XyZ98765432", "XyZ98765432"),
        ("https://www.youtube.com/shorts/ShortVid999", "https://www.youtube.com/shorts/ShortVid999", "ShortVid999"),
    ]
    for raw, expected_url, expected_id in cases:
        url, rem = extract_first_youtube_url(raw)
        assert url == expected_url
        assert rem == ""
        assert extract_youtube_video_id(url) == expected_id


def test_extract_first_url_surrounding_text_multiple_and_invalid() -> None:
    msg = "Check this song: https://youtu.be/FirstId1234! 20s solid and also https://youtube.com/watch?v=SecondId999"
    url, rem = extract_first_youtube_url(msg)
    assert url == "https://youtu.be/FirstId1234"
    assert "20s solid" in rem

    for invalid in (
        "",
        "hello world",
        "https://vimeo.com/12345678",
        "https://www.youtube.com/channel/UC123456",
        "https://www.youtube.com/watch?list=PL123456",
    ):
        bad_url, _ = extract_first_youtube_url(invalid)
        assert bad_url is None


def test_override_parsing_lenient() -> None:
    ov = parse_overrides("20s solid grain=20 hook=Text with spaces start=01:14 unknownword xyz")
    assert ov["duration"] == 20
    assert ov["backdrop"] == "solid"
    assert ov["grain"] == 20
    # Unquoted hook consumes until known override token; unknown words after hook or standalone are handled cleanly
    assert ov["start"] == 74.0

    ov2 = parse_overrides('45s blur grain=200 nohook loop subs hook="Quoted Hook Here" extra_ignored_token')
    assert ov2["duration"] == 45
    assert ov2["backdrop"] == "blur"
    assert ov2["grain"] == 24  # clamped to GRAIN_MAX
    assert ov2["nohook"] is True
    assert ov2["loop"] is True
    assert ov2["subs"] is True
    assert ov2["hook_text"] == "Quoted Hook Here"

    ov3 = parse_overrides("random chatter 30s grain=2 hook=Midnight Echoes start=00:45")
    assert ov3["duration"] == 30
    assert ov3["grain"] == 6  # clamped to GRAIN_MIN
    assert ov3["hook_text"] == "Midnight Echoes"
    assert ov3["start"] == 45.0
    assert "subs" not in ov3

    # Standalone subs / nosubs and combined with other overrides
    assert parse_overrides("subs") == {"subs": True}
    assert parse_overrides("nosubs") == {"subs": False}
    assert parse_overrides("pick") == {"pick": True}
    assert parse_overrides("autopick") == {"pick": False}
    assert parse_overrides("nopick") == {"pick": False}
    ov_subs = parse_overrides("20s solid subs pick grain=18")
    assert ov_subs == {"duration": 20, "backdrop": "solid", "subs": True, "pick": True, "grain": 18}
    ov_nosubs = parse_overrides("nosubs 45s blur autopick")
    assert ov_nosubs == {"subs": False, "duration": 45, "backdrop": "blur", "pick": False}

    # Final subtitle flags + clamping
    ov_adv = parse_overrides("subs! style=neon subpos=over offset=+9.5 beat notitle")
    assert ov_adv == {
        "subs": True,
        "force_subs": True,
        "sub_style": "neon",
        "sub_pos": "over",
        "sub_offset": 3.0,
        "beat": True,
        "notitle": True,
    }
    ov_neg = parse_overrides("offset=-0.35 style=pop")
    assert ov_neg == {"sub_offset": -0.35, "sub_style": "pop"}

    # Multiline lyrics extraction
    u, rem_ov, lyr = extract_url_and_lyrics(
        "https://youtu.be/Lyrics1234 30s style=gold\n"
        "నువ్వంటే నాకు ప్రాణం\nYou are my breath\n\nమౌనం కూడా పాటైంది\nEven silence sang"
    )
    assert u == "https://youtu.be/Lyrics1234"
    assert parse_overrides(rem_ov) == {"duration": 30, "sub_style": "gold"}
    assert "నువ్వంటే నాకు ప్రాణం" in lyr
    assert "Even silence sang" in lyr


def test_message_formatting_html_escape_and_hours() -> None:
    msg2 = format_caption_only_html("Love < Dark & Quiet >")
    assert msg2.startswith("<pre><code>")
    assert msg2.endswith("</code></pre>")
    assert "&lt;" in msg2
    assert "&amp;" in msg2
    assert "&gt;" in msg2
    assert "#" not in msg2

    msg3 = format_hashtags_only_html("#meherr #reels")
    assert msg3 == "<pre><code>#meherr #reels</code></pre>"

    msg4_short = format_timeframe_message(
        song="Nuvvunte Chaley - Anirudh",
        start_s=74.0,
        end_s=104.0,
        source="Heatmap + Audio",
        video_duration_s=240.0,
        subtitles_status="on",
        show_option_line=False,
    )
    assert msg4_short == (
        "Song: Nuvvunte Chaley - Anirudh\n"
        "Trimmed from: 01:14 - 01:44 (Heatmap + Audio)\n"
        "Subtitles: on"
    )

    msg4_long = format_timeframe_message(
        song="Jukebox Track",
        start_s=3725.0,
        end_s=3755.0,
        source="Audio Energy Peak",
        video_duration_s=4500.0,
        subtitles_status="requested, but this video has no captions (video has none)",
        option_index=3,
        total_options=5,
        show_option_line=True,
    )
    assert "Trimmed from: 1:02:05 - 1:02:35 (Audio Energy Peak)" in msg4_long
    assert "Subtitles: requested, but this video has no captions (video has none)" in msg4_long
    assert "Option 3 of 5" in msg4_long

    # Final Message 4 subtitle variants (including skipped low confidence without duplicate prefix)
    msg4_skip = format_timeframe_message(
        song="Track",
        start_s=5.0,
        end_s=35.0,
        source="Audio Energy Peak",
        subtitles_status="Subtitles skipped: low confidence (42%). Send the link again with your lyrics under it, or add subs! to force them.",
    )
    assert "\nSubtitles skipped: low confidence (42%)." in msg4_skip
    assert "Subtitles: Subtitles skipped:" not in msg4_skip

    msg4_inst = format_timeframe_message(
        song="Track",
        start_s=5.0,
        end_s=35.0,
        source="Audio Energy Peak",
        subtitles_status="not added (no singing detected in this part)",
    )
    assert "Subtitles: not added (no singing detected in this part)" in msg4_inst


def test_error_translation_messages() -> None:
    assert "private" in format_user_error(PrivateVideoError("private")).lower()
    assert "age-restricted" in format_user_error(AgeRestrictedError("age")).lower()
    assert "geo-blocked" in format_user_error(GeoBlockedError("geo")).lower()
    assert "removed" in format_user_error(VideoUnavailableError("removed")).lower()
    assert "live stream" in format_user_error(LiveStreamError("live")).lower()
    assert "too long" in format_user_error(VideoTooLongError("too long")).lower()
    assert "usable" in format_user_error(NoUsableStreamError("no stream")).lower()
    assert "/updateytdlp" in format_user_error(OutdatedYtDlpError("nsig")).lower()
    assert "network" in format_user_error(NetworkAccessError("timeout")).lower()
    assert "ffmpeg" in format_user_error(FFmpegError("boom", 1, "bad filter")).lower()
    assert "disk space" in format_user_error(DiskSpaceError("Low disk space")).lower()
    assert "cancelled" in format_user_error(JobCancelledError("stop")).lower()


def test_parse_retention_and_visual_overrides() -> None:
    ov = parse_overrides("beatzoom viz look=warm portrait nocovertext hook=auto")
    assert ov["beat_zoom"] is True
    assert ov["visualizer"] is True
    assert ov["look"] == "warm"
    assert ov["smart_crop"] is True
    assert ov["nocovertext"] is True
    assert ov["hook_text"] == "auto"

    ov_off = parse_overrides("nobeatzoom noviz covertext preset=noir")
    assert ov_off["beat_zoom"] is False
    assert ov_off["visualizer"] is False
    assert ov_off["nocovertext"] is False
    assert ov_off["look"] == "noir"

    assert parse_overrides("post")["format_mode"] == "post"
    assert parse_overrides("4:5")["format_mode"] == "post"
    assert parse_overrides("square")["format_mode"] == "square"
    assert parse_overrides("1:1")["format_mode"] == "square"
    assert parse_overrides("reel")["format_mode"] == "reel"

    fx_ov = parse_overrides("charzoom slowmo reverb")
    assert fx_ov["char_zoom"] is True
    assert fx_ov["slowmo"] is True
    assert fx_ov["reverb"] is True

    tf_ov = parse_overrides('lang=te_en quote="Silence speaks"')
    assert tf_ov["text_format"] == "te_en"
    assert tf_ov["quote_text"] == "Silence speaks"
    assert tf_ov["subs"] is False
