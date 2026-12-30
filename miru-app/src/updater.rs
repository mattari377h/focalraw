use serde_json::Value;
use std::time::Duration;

pub const LATEST_API_URL: &str =
    "https://api.github.com/repos/mattari377h/focalraw/releases/latest";
pub const RELEASES_PAGE_URL: &str = "https://github.com/mattari377h/focalraw/releases";
const MAX_RESPONSE_BYTES: u64 = 256 * 1024;
const REQUEST_TIMEOUT_SECS: u64 = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateCheckOutcome {
    UpToDate { current: String },
    NoStableRelease { current: String },
    Available { latest: String, url: String },
    RateLimited,
    Error(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SemVer {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

pub fn parse_semver(raw: &str) -> Option<SemVer> {
    let s = raw.trim();
    let s = s
        .strip_prefix('v')
        .or_else(|| s.strip_prefix('V'))
        .unwrap_or(s);
    // Reject pre-release/build suffixes for strict stable version comparison
    if s.contains('-') || s.contains('+') {
        return None;
    }
    let mut parts = s.split('.');
    let parse_part = |raw_part: Option<&str>| -> Option<u32> {
        let p = raw_part?;
        if p.is_empty() || (p.len() > 1 && p.starts_with('0')) {
            return None;
        }
        p.parse::<u32>().ok()
    };
    let major = parse_part(parts.next())?;
    let minor = parse_part(parts.next())?;
    let patch = parse_part(parts.next())?;
    if parts.next().is_some() {
        return None;
    }
    Some(SemVer {
        major,
        minor,
        patch,
    })
}

/// Strictly allow only official HTTPS release URLs under mattari377h/focalraw.
pub fn is_safe_release_url(url: &str) -> bool {
    let u = url.trim();
    if u.len() > 256 || u.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return false;
    }
    let Some(rest) = u.strip_prefix("https://") else {
        return false;
    };
    if rest.contains('@')
        || rest.contains('\\')
        || rest.contains('%')
        || rest.contains('?')
        || rest.contains('#')
    {
        return false;
    }
    if rest == "github.com/mattari377h/focalraw/releases" {
        return true;
    }
    let Some(tail) = rest.strip_prefix("github.com/mattari377h/focalraw/releases/") else {
        return false;
    };
    !tail.is_empty()
        && !tail.contains("//")
        && tail
            .split('/')
            .all(|seg| !seg.is_empty() && seg != "." && seg != "..")
}

pub fn evaluate_release_json(body: &str, current_raw: &str) -> UpdateCheckOutcome {
    let current_ver = match parse_semver(current_raw) {
        Some(v) => v,
        None => return UpdateCheckOutcome::Error("invalid local version".into()),
    };
    let val: Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(_) => return UpdateCheckOutcome::Error("invalid release metadata".into()),
    };
    if val.get("draft").and_then(Value::as_bool).unwrap_or(false)
        || val
            .get("prerelease")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    {
        return UpdateCheckOutcome::NoStableRelease {
            current: current_raw.to_string(),
        };
    }
    let Some(tag) = val.get("tag_name").and_then(Value::as_str) else {
        return UpdateCheckOutcome::Error("missing tag_name".into());
    };
    let Some(latest_ver) = parse_semver(tag) else {
        return UpdateCheckOutcome::Error("unexpected remote version tag".into());
    };
    if latest_ver <= current_ver {
        return UpdateCheckOutcome::UpToDate {
            current: current_raw.to_string(),
        };
    }
    let safe_url = val
        .get("html_url")
        .and_then(Value::as_str)
        .filter(|u| is_safe_release_url(u))
        .unwrap_or(RELEASES_PAGE_URL)
        .to_string();
    UpdateCheckOutcome::Available {
        latest: format!(
            "v{}.{}.{}",
            latest_ver.major, latest_ver.minor, latest_ver.patch
        ),
        url: safe_url,
    }
}

/// Strictly opt-in update check (never called automatically on startup).
/// Performs a single redirect-free HTTPS GET to GitHub Releases API (<= 256 KB, 8 s timeout).
/// Never downloads or executes any remote binary.
pub fn check_latest_release(current_version: &str) -> UpdateCheckOutcome {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(REQUEST_TIMEOUT_SECS)))
        .max_redirects(0)
        .http_status_as_error(false)
        .build()
        .new_agent();

    let resp = match agent
        .get(LATEST_API_URL)
        .header("Accept", "application/vnd.github+json")
        .header("X-GitHub-Api-Version", "2022-11-28")
        .header("User-Agent", &format!("FocalRAW/{current_version}"))
        .call()
    {
        Ok(r) => r,
        Err(e) => return UpdateCheckOutcome::Error(format!("{e}")),
    };

    let code = resp.status().as_u16();
    if code == 404 {
        return UpdateCheckOutcome::NoStableRelease {
            current: current_version.to_string(),
        };
    }
    if code == 429
        || (code == 403
            && (resp
                .headers()
                .get("x-ratelimit-remaining")
                .and_then(|v| v.to_str().ok())
                == Some("0")
                || resp.headers().get("retry-after").is_some()))
    {
        return UpdateCheckOutcome::RateLimited;
    }
    if !(200..300).contains(&code) {
        return UpdateCheckOutcome::Error(format!("HTTP {code}"));
    }

    let body = match resp
        .into_body()
        .with_config()
        .limit(MAX_RESPONSE_BYTES)
        .read_to_string()
    {
        Ok(s) => s,
        Err(e) => return UpdateCheckOutcome::Error(format!("read failed: {e}")),
    };
    evaluate_release_json(&body, current_version)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semver_parses_and_rejects_prerelease() {
        assert_eq!(
            parse_semver("v1.2.3"),
            Some(SemVer {
                major: 1,
                minor: 2,
                patch: 3
            })
        );
        assert_eq!(parse_semver("1.2.0-rc1"), None);
        assert_eq!(parse_semver("1.2"), None);
        assert_eq!(parse_semver("1.2.3.4"), None);
        assert_eq!(parse_semver("01.2.3"), None);
        assert_eq!(parse_semver("1.02.3"), None);
        assert_eq!(parse_semver("99999999999999999.0.0"), None);
        assert_eq!(
            parse_semver("v0.0.0"),
            Some(SemVer {
                major: 0,
                minor: 0,
                patch: 0
            })
        );
    }

    #[test]
    fn url_allowlist_blocks_injection_and_lookalikes() {
        assert!(is_safe_release_url(
            "https://github.com/mattari377h/focalraw/releases/tag/v1.3.0"
        ));
        assert!(is_safe_release_url(RELEASES_PAGE_URL));
        assert!(!is_safe_release_url(
            "http://github.com/mattari377h/focalraw/releases"
        ));
        assert!(!is_safe_release_url("javascript:alert(1)"));
        assert!(!is_safe_release_url("file:///etc/passwd"));
        assert!(!is_safe_release_url(
            "https://github.com.evil.example/mattari377h/focalraw/releases"
        ));
        assert!(!is_safe_release_url(
            "https://github.com@evil.example/mattari377h/focalraw/releases"
        ));
        assert!(!is_safe_release_url(
            "https://github.com/other/repo/releases"
        ));
        assert!(!is_safe_release_url(
            "https://github.com/mattari377h/focalraw/releases%2f..%2fother"
        ));
        assert!(!is_safe_release_url(
            "https://github.com/mattari377h/focalraw/releases/tag/../other"
        ));
        assert!(!is_safe_release_url(
            "https://github.com/mattari377h/focalraw/releases?redirect=https://evil.example"
        ));
        assert!(!is_safe_release_url(
            "https://github.com/mattari377h/focalraw/releases#frag"
        ));
        assert!(!is_safe_release_url(
            "https://github.com/mattari377h/focalraw/releases.evil"
        ));
    }

    #[test]
    fn evaluator_enforces_anti_rollback_and_safe_fallback() {
        let newer = r#"{"tag_name":"v1.3.0","draft":false,"prerelease":false,"html_url":"https://github.com/mattari377h/focalraw/releases/tag/v1.3.0"}"#;
        assert_eq!(
            evaluate_release_json(newer, "1.2.0"),
            UpdateCheckOutcome::Available {
                latest: "v1.3.0".into(),
                url: "https://github.com/mattari377h/focalraw/releases/tag/v1.3.0".into(),
            }
        );

        let evil_url = r#"{"tag_name":"v1.3.0","draft":false,"prerelease":false,"html_url":"https://evil.example/malware"}"#;
        assert_eq!(
            evaluate_release_json(evil_url, "1.2.0"),
            UpdateCheckOutcome::Available {
                latest: "v1.3.0".into(),
                url: RELEASES_PAGE_URL.into(),
            }
        );

        let older = r#"{"tag_name":"v1.1.9","draft":false,"prerelease":false}"#;
        assert_eq!(
            evaluate_release_json(older, "1.2.0"),
            UpdateCheckOutcome::UpToDate {
                current: "1.2.0".into()
            }
        );

        let pre = r#"{"tag_name":"v2.0.0","draft":false,"prerelease":true}"#;
        assert_eq!(
            evaluate_release_json(pre, "1.2.0"),
            UpdateCheckOutcome::NoStableRelease {
                current: "1.2.0".into()
            }
        );
    }
}
