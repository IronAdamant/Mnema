//! Pass 2 of the privacy scanner: deterministic single-pass whole-secret dispatcher.

use super::privacy::{tick, Span};
use super::privacy_tokens_more::{
    match_authorization_bearer, match_azure_account_key, match_linear_key, match_shopify_token,
    match_supabase_secret, match_telegram_bot_token, match_vault_token,
};
use super::privacy_tokens_prefixes::{
    match_anthropic_key, match_aws_key, match_github_token, match_gitlab_pat, match_google_api_key,
    match_huggingface_token, match_jwt, match_npm_token, match_openai_key, match_pypi_token,
    match_sendgrid_key, match_slack_token, match_stripe_key, match_twilio_key,
};
use super::privacy_tokens_urls::{
    match_discord_bot_token, match_discord_webhook, match_slack_webhook, match_url_credentials,
};

pub(super) fn scan_whole_secrets(input: &str, covered: &[Span]) -> Vec<Span> {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut spans = Vec::new();
    let mut cov_idx = 0usize;
    let mut i = 0usize;

    while i < len {
        while cov_idx < covered.len() && covered[cov_idx].end <= i {
            cov_idx += 1;
        }
        if cov_idx < covered.len() && i >= covered[cov_idx].start {
            i = covered[cov_idx].end;
            continue;
        }
        let limit = if cov_idx < covered.len() {
            covered[cov_idx].start
        } else {
            len
        };

        tick(1);
        if let Some((span, advance_to)) = try_match_pass2(bytes, i, limit) {
            if span.start < span.end && span.end <= limit {
                spans.push(span);
                i = advance_to.max(i + 1);
                continue;
            }
        }
        i += 1;
    }

    spans
}

/// Dispatch at byte `i` within `[0, limit)`. Returns `Some((matched_span, next_cursor))`.
fn try_match_pass2(bytes: &[u8], i: usize, limit: usize) -> Option<(Span, usize)> {
    let slice = &bytes[i..limit];
    let b = slice[0];

    match b {
        b'A' => {
            if slice.len() >= 2 {
                match slice[1] {
                    b'K' | b'S' | b'B' | b'G' | b'N' | b'P' | b'R' => {
                        if let Some(m) = match_aws_key(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    b'C' => {
                        if let Some(m) = match_aws_key(bytes, i, limit)
                            .or_else(|| match_azure_account_key(bytes, i, limit))
                            .or_else(|| match_twilio_key(bytes, i, limit))
                        {
                            return Some(m);
                        }
                    }
                    b'I' => {
                        if let Some(m) = match_aws_key(bytes, i, limit)
                            .or_else(|| match_google_api_key(bytes, i, limit))
                        {
                            return Some(m);
                        }
                    }
                    b'c' => {
                        if let Some(m) = match_azure_account_key(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    b'u' | b'U' => {
                        if let Some(m) = match_authorization_bearer(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    b'm' | b'M' => {
                        if let Some(m) = match_url_credentials(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    _ => {}
                }
            }
        }
        b'a' => {
            if slice.len() >= 2 {
                match slice[1] {
                    b'c' | b'C' => {
                        if let Some(m) = match_azure_account_key(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    b'u' | b'U' => {
                        if let Some(m) = match_authorization_bearer(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    b'm' | b'M' => {
                        if let Some(m) = match_url_credentials(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    _ => {}
                }
            }
        }
        b'g' => {
            if let Some(m) = match_github_token(bytes, i, limit) {
                return Some(m);
            }
            if let Some(m) = match_gitlab_pat(bytes, i, limit) {
                return Some(m);
            }
        }
        b'x' => {
            if let Some(m) = match_slack_token(bytes, i, limit) {
                return Some(m);
            }
        }
        b's' => {
            if slice.len() >= 2 {
                match slice[1] {
                    b'k' => {
                        if let Some(m) = match_stripe_key(bytes, i, limit)
                            .or_else(|| match_anthropic_key(bytes, i, limit))
                            .or_else(|| match_openai_key(bytes, i, limit))
                        {
                            return Some(m);
                        }
                    }
                    b'h' => {
                        if let Some(m) = match_shopify_token(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    b'b' => {
                        if let Some(m) = match_supabase_secret(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    b'f' | b'F' | b'm' | b'M' => {
                        if let Some(m) = match_url_credentials(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    _ => {}
                }
            }
        }
        b'r' => {
            if slice.len() >= 2 {
                match slice[1] {
                    b'k' => {
                        if let Some(m) = match_stripe_key(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    b'e' | b'E' => {
                        if let Some(m) = match_url_credentials(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    _ => {}
                }
            }
        }
        b'p' => {
            if slice.len() >= 2 {
                match slice[1] {
                    b'k' => {
                        if let Some(m) = match_stripe_key(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    b'y' => {
                        if let Some(m) = match_pypi_token(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    b'o' | b'O' => {
                        if let Some(m) = match_url_credentials(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    _ => {}
                }
            }
        }
        b'w' => {
            if slice.len() >= 2 {
                match slice[1] {
                    b'h' => {
                        if let Some(m) = match_stripe_key(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    b's' | b'S' => {
                        if let Some(m) = match_url_credentials(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    _ => {}
                }
            }
        }
        b'f' | b'F' => {
            if slice.len() >= 6 && matches!(slice[1], b't' | b'T') {
                if let Some(m) = match_url_credentials(bytes, i, limit) {
                    return Some(m);
                }
            }
        }
        b'W' => {
            if slice.len() >= 5 && matches!(slice[1], b's' | b'S') {
                if let Some(m) = match_url_credentials(bytes, i, limit) {
                    return Some(m);
                }
            }
        }
        b'h' => {
            if slice.len() >= 2 {
                match slice[1] {
                    b'f' => {
                        if let Some(m) = match_huggingface_token(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    b'v' => {
                        if let Some(m) = match_vault_token(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    b't' | b'T' => {
                        if slice.len() > 20 && slice[4..8].eq_ignore_ascii_case(b"s://") {
                            if let Some(m) = match_discord_webhook(bytes, i, limit)
                                .or_else(|| match_slack_webhook(bytes, i, limit))
                            {
                                return Some(m);
                            }
                        }
                        if let Some(m) = match_url_credentials(bytes, i, limit) {
                            return Some(m);
                        }
                    }
                    _ => {}
                }
            }
        }
        b'n' => {
            if let Some(m) = match_npm_token(bytes, i, limit) {
                return Some(m);
            }
        }
        b'S' => {
            if let Some(m) = match_sendgrid_key(bytes, i, limit) {
                return Some(m);
            }
            if let Some(m) = match_twilio_key(bytes, i, limit) {
                return Some(m);
            }
            if slice.len() >= 7 && matches!(slice[1], b'f' | b'F' | b'm' | b'M') {
                if let Some(m) = match_url_credentials(bytes, i, limit) {
                    return Some(m);
                }
            }
        }
        b'e' => {
            if let Some(m) = match_jwt(bytes, i, limit) {
                return Some(m);
            }
        }
        b'l' => {
            if let Some(m) = match_linear_key(bytes, i, limit) {
                return Some(m);
            }
            if slice.len() >= 7 && matches!(slice[1], b'd' | b'D') {
                if let Some(m) = match_url_credentials(bytes, i, limit) {
                    return Some(m);
                }
            }
        }
        b'L' => {
            if slice.len() >= 7 && matches!(slice[1], b'd' | b'D') {
                if let Some(m) = match_url_credentials(bytes, i, limit) {
                    return Some(m);
                }
            }
        }
        b'm' => {
            if let Some(m) = match_url_credentials(bytes, i, limit) {
                return Some(m);
            }
        }
        b'H' | b'P' | b'R' => {
            if let Some(m) = match_discord_webhook(bytes, i, limit) {
                return Some(m);
            }
            if let Some(m) = match_slack_webhook(bytes, i, limit) {
                return Some(m);
            }
            if let Some(m) = match_url_credentials(bytes, i, limit) {
                return Some(m);
            }
        }
        b'M' => {
            if let Some(m) = match_url_credentials(bytes, i, limit) {
                return Some(m);
            }
            if let Some(m) = match_discord_bot_token(bytes, i, limit) {
                return Some(m);
            }
        }
        b'N' | b'O' => {
            if let Some(m) = match_discord_bot_token(bytes, i, limit) {
                return Some(m);
            }
        }
        b'0'..=b'9' => {
            if let Some(m) = match_telegram_bot_token(bytes, i, limit) {
                return Some(m);
            }
        }
        _ => {}
    }

    None
}

/// Check if a standalone secret token (excluding `Authorization:` / URLs) starts at `i`.
/// Used inside `match_authorization_bearer` so `Authorization: Bearer ghp_...` reports
/// the specific token rule when applicable.
pub(super) fn try_match_specific_token_at(
    bytes: &[u8],
    i: usize,
    limit: usize,
) -> Option<(Span, usize)> {
    let slice = &bytes[i..limit];
    if slice.is_empty() {
        return None;
    }
    match slice[0] {
        b'A' => match_aws_key(bytes, i, limit).or_else(|| match_google_api_key(bytes, i, limit)),
        b'g' => match_github_token(bytes, i, limit).or_else(|| match_gitlab_pat(bytes, i, limit)),
        b'x' => match_slack_token(bytes, i, limit),
        b's' => match_stripe_key(bytes, i, limit)
            .or_else(|| match_anthropic_key(bytes, i, limit))
            .or_else(|| match_openai_key(bytes, i, limit))
            .or_else(|| match_shopify_token(bytes, i, limit))
            .or_else(|| match_supabase_secret(bytes, i, limit)),
        b'r' | b'w' => match_stripe_key(bytes, i, limit),
        b'p' => match_stripe_key(bytes, i, limit).or_else(|| match_pypi_token(bytes, i, limit)),
        b'h' => {
            match_huggingface_token(bytes, i, limit).or_else(|| match_vault_token(bytes, i, limit))
        }
        b'n' => match_npm_token(bytes, i, limit),
        b'S' => match_sendgrid_key(bytes, i, limit),
        b'e' => match_jwt(bytes, i, limit),
        b'l' => match_linear_key(bytes, i, limit),
        b'M' | b'N' | b'O' => match_discord_bot_token(bytes, i, limit),
        b'0'..=b'9' => match_telegram_bot_token(bytes, i, limit),
        _ => None,
    }
}
