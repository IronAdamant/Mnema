//! Pass 2 prefix and structured token matchers (AWS, GitHub, GitLab, Slack, Stripe, LLM,
//! Google, HuggingFace, npm, PyPI, Twilio, SendGrid, JWT).

use super::privacy::{tick, Span};
use super::privacy_tokens_helpers::{
    contains_ascii_case_insensitive, is_aws_base32, is_left_boundary, is_left_boundary_no_dash,
    is_left_boundary_no_dot, is_repeated_char, is_right_ident_boundary, is_token_alnum,
    is_token_alnum_dash, is_token_alnum_under, is_token_b64url, scan_while,
};

// Rule 1: AWS Access Key ID (AKIA/ASIA/ABIA/ACCA + 16 [A-Z2-7])
pub(super) fn match_aws_key(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary(bytes, i) || i + 20 > limit {
        return None;
    }
    let pfx = &bytes[i..i + 4];
    if pfx != b"AKIA" && pfx != b"ASIA" && pfx != b"ABIA" && pfx != b"ACCA" {
        return None;
    }
    let rest = &bytes[i + 4..i + 20];
    if !rest.iter().all(|&b| is_aws_base32(b)) {
        return None;
    }
    let end = i + 20;
    if !is_right_ident_boundary(bytes, end, limit) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "aws_access_key",
        },
        end,
    ))
}

// Rule 2: GitHub tokens (ghp_, gho_, ghu_, ghs_, ghr_, github_pat_)
pub(super) fn match_github_token(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary(bytes, i) {
        return None;
    }
    let s = &bytes[i..limit];
    let pfx_len = if s.starts_with(b"github_pat_") {
        11
    } else if s.starts_with(b"ghp_")
        || s.starts_with(b"gho_")
        || s.starts_with(b"ghu_")
        || s.starts_with(b"ghs_")
        || s.starts_with(b"ghr_")
    {
        4
    } else {
        return None;
    };
    let end = scan_while(bytes, i + pfx_len, limit, is_token_alnum_under);
    let body = &bytes[i + pfx_len..end];
    if body.len() < 20 || is_repeated_char(body) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "github_token",
        },
        end,
    ))
}

// Rule 3: GitLab PAT (glpat-)
pub(super) fn match_gitlab_pat(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary_no_dash(bytes, i) || !bytes[i..limit].starts_with(b"glpat-") {
        return None;
    }
    let end = scan_while(bytes, i + 6, limit, is_token_b64url);
    let body = &bytes[i + 6..end];
    if body.len() < 20 || is_repeated_char(body) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "gitlab_pat",
        },
        end,
    ))
}

// Rule 4: Slack tokens (xoxb-, xoxp-, xoxa-, xoxr-, xoxs-, xapp-)
pub(super) fn match_slack_token(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary_no_dash(bytes, i) {
        return None;
    }
    let s = &bytes[i..limit];
    if !(s.starts_with(b"xoxb-")
        || s.starts_with(b"xoxp-")
        || s.starts_with(b"xoxa-")
        || s.starts_with(b"xoxr-")
        || s.starts_with(b"xoxs-")
        || s.starts_with(b"xapp-"))
    {
        return None;
    }
    let end = scan_while(bytes, i + 5, limit, is_token_alnum_dash);
    let body = &bytes[i + 5..end];
    if body.len() < 16 || is_repeated_char(body) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "slack_token",
        },
        end,
    ))
}

// Rule 5: Stripe live/webhook keys (sk_live_, rk_live_, pk_live_, whsec_)
pub(super) fn match_stripe_key(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary(bytes, i) {
        return None;
    }
    let s = &bytes[i..limit];
    let pfx_len =
        if s.starts_with(b"sk_live_") || s.starts_with(b"rk_live_") || s.starts_with(b"pk_live_") {
            8
        } else if s.starts_with(b"whsec_") {
            6
        } else {
            return None;
        };
    let end = scan_while(bytes, i + pfx_len, limit, is_token_alnum);
    let body = &bytes[i + pfx_len..end];
    if body.len() < 16 || is_repeated_char(body) || !is_right_ident_boundary(bytes, end, limit) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "stripe_key",
        },
        end,
    ))
}

// Rule 7: Anthropic keys (sk-ant-)
pub(super) fn match_anthropic_key(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary_no_dash(bytes, i) || !bytes[i..limit].starts_with(b"sk-ant-") {
        return None;
    }
    let end = scan_while(bytes, i + 7, limit, is_token_b64url);
    let body = &bytes[i + 7..end];
    if body.len() < 20 || is_repeated_char(body) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "anthropic_key",
        },
        end,
    ))
}

// Rule 6: OpenAI keys (sk-proj-, sk-svcacct-, sk- + >=20 alnum)
pub(super) fn match_openai_key(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary_no_dash(bytes, i) {
        return None;
    }
    let s = &bytes[i..limit];
    if s.starts_with(b"sk-ant-") {
        return None;
    }
    if s.starts_with(b"sk-proj-") {
        let end = scan_while(bytes, i + 8, limit, is_token_b64url);
        let body = &bytes[i + 8..end];
        if body.len() >= 20 && !is_repeated_char(body) {
            return Some((
                Span {
                    start: i,
                    end,
                    rule: "openai_key",
                },
                end,
            ));
        }
        return None;
    }
    if s.starts_with(b"sk-svcacct-") {
        let end = scan_while(bytes, i + 11, limit, is_token_b64url);
        let body = &bytes[i + 11..end];
        if body.len() >= 20 && !is_repeated_char(body) {
            return Some((
                Span {
                    start: i,
                    end,
                    rule: "openai_key",
                },
                end,
            ));
        }
        return None;
    }
    if s.starts_with(b"sk-") {
        let end = scan_while(bytes, i + 3, limit, is_token_alnum);
        let body = &bytes[i + 3..end];
        if body.len() >= 20
            && !is_repeated_char(body)
            && (end >= limit || !is_token_b64url(bytes[end]))
        {
            return Some((
                Span {
                    start: i,
                    end,
                    rule: "openai_key",
                },
                end,
            ));
        }
    }
    None
}

// Rule 8: Google API key (AIza + 35 [A-Za-z0-9_-])
pub(super) fn match_google_api_key(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary(bytes, i) || i + 39 > limit || !bytes[i..limit].starts_with(b"AIza") {
        return None;
    }
    if !bytes[i + 4..i + 39].iter().all(|&b| is_token_b64url(b)) {
        return None;
    }
    let end = i + 39;
    if end < limit && is_token_b64url(bytes[end]) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "google_api_key",
        },
        end,
    ))
}

// Rule 9: HuggingFace tokens (hf_ + >=20 alnum)
pub(super) fn match_huggingface_token(
    bytes: &[u8],
    i: usize,
    limit: usize,
) -> Option<(Span, usize)> {
    if !is_left_boundary(bytes, i) || !bytes[i..limit].starts_with(b"hf_") {
        return None;
    }
    let end = scan_while(bytes, i + 3, limit, is_token_alnum);
    let body = &bytes[i + 3..end];
    if body.len() < 20 || is_repeated_char(body) || !is_right_ident_boundary(bytes, end, limit) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "huggingface_token",
        },
        end,
    ))
}

// Rule 10: npm tokens (npm_ + >=20 alnum)
pub(super) fn match_npm_token(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary(bytes, i) || !bytes[i..limit].starts_with(b"npm_") {
        return None;
    }
    let end = scan_while(bytes, i + 4, limit, is_token_alnum);
    let body = &bytes[i + 4..end];
    if body.len() < 20 || is_repeated_char(body) || !is_right_ident_boundary(bytes, end, limit) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "npm_token",
        },
        end,
    ))
}

// Rule 11: PyPI tokens (pypi- + >=24 [A-Za-z0-9_-])
pub(super) fn match_pypi_token(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary_no_dash(bytes, i) || !bytes[i..limit].starts_with(b"pypi-") {
        return None;
    }
    let end = scan_while(bytes, i + 5, limit, is_token_b64url);
    let body = &bytes[i + 5..end];
    if body.len() < 24 || is_repeated_char(body) {
        return None;
    }
    Some((
        Span {
            start: i,
            end,
            rule: "pypi_token",
        },
        end,
    ))
}

// Rule 12: Twilio keys (SK + 32 hex w/ twilio context, or AC + 32 hex w/ twilio/auth context)
pub(super) fn match_twilio_key(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary(bytes, i) || i + 34 > limit {
        return None;
    }
    let pfx = &bytes[i..i + 2];
    let is_sk = pfx == b"SK";
    let is_ac = pfx == b"AC";
    if !is_sk && !is_ac {
        return None;
    }
    if !bytes[i + 2..i + 34].iter().all(|&b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut end = i + 34;
    if !is_right_ident_boundary(bytes, end, limit) {
        return None;
    }

    // Check for Twilio Basic Auth pair `AC<32hex>:<32hex>`
    if is_ac
        && end + 33 <= limit
        && bytes[end] == b':'
        && bytes[end + 1..end + 33]
            .iter()
            .all(|&b| b.is_ascii_hexdigit())
        && is_right_ident_boundary(bytes, end + 33, limit)
    {
        end += 33;
        return Some((
            Span {
                start: i,
                end,
                rule: "twilio_key",
            },
            end,
        ));
    }

    let win_start = i.saturating_sub(120);
    let win_end = limit.min(end + 60);
    let window = &bytes[win_start..win_end];
    tick(window.len());
    let has_twilio = contains_ascii_case_insensitive(window, b"twilio");
    let has_auth = is_ac && contains_ascii_case_insensitive(window, b"auth");
    if has_twilio || has_auth {
        return Some((
            Span {
                start: i,
                end,
                rule: "twilio_key",
            },
            end,
        ));
    }
    None
}

// Rule 13: SendGrid (SG.<22+>.<40+>)
pub(super) fn match_sendgrid_key(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary_no_dot(bytes, i) || !bytes[i..limit].starts_with(b"SG.") {
        return None;
    }
    let seg1_end = scan_while(bytes, i + 3, limit, is_token_b64url);
    if seg1_end - (i + 3) < 22 || seg1_end >= limit || bytes[seg1_end] != b'.' {
        return None;
    }
    let seg2_start = seg1_end + 1;
    let seg2_end = scan_while(bytes, seg2_start, limit, is_token_b64url);
    if seg2_end - seg2_start < 40 {
        return None;
    }
    Some((
        Span {
            start: i,
            end: seg2_end,
            rule: "sendgrid_key",
        },
        seg2_end,
    ))
}

// Rule 14: JWT (eyJ[A-Za-z0-9_-]{8,}.eyJ[A-Za-z0-9_-]{8,}.[A-Za-z0-9_-]{8,})
pub(super) fn match_jwt(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    if !is_left_boundary_no_dash(bytes, i) || !bytes[i..limit].starts_with(b"eyJ") {
        return None;
    }
    let seg1_limit = limit.min(i + 4096);
    let seg1_end = scan_while(bytes, i + 3, seg1_limit, is_token_b64url);
    if seg1_end - (i + 3) < 8 || seg1_end >= limit || bytes[seg1_end] != b'.' {
        return None;
    }
    let seg2_start = seg1_end + 1;
    if !bytes[seg2_start..limit].starts_with(b"eyJ") {
        return None;
    }
    let seg2_limit = limit.min(seg2_start + 8192);
    let seg2_end = scan_while(bytes, seg2_start + 3, seg2_limit, is_token_b64url);
    if seg2_end - (seg2_start + 3) < 8 || seg2_end >= limit || bytes[seg2_end] != b'.' {
        return None;
    }
    let seg3_start = seg2_end + 1;
    let seg3_limit = limit.min(seg3_start + 4096);
    let seg3_end = scan_while(bytes, seg3_start, seg3_limit, is_token_b64url);
    if seg3_end - seg3_start < 8 {
        return None;
    }
    Some((
        Span {
            start: i,
            end: seg3_end,
            rule: "jwt",
        },
        seg3_end,
    ))
}
