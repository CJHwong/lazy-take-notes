//! A saved session's speakers: `speakers.json` (names and turns) and the labeled
//! transcript. The view screen reads them and renames a speaker after the session.

mod transaction;

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde_json::Value;

use crate::domain::session_files::{SPEAKER_TRANSCRIPT, TRANSCRIPT};
use crate::domain::speaker_turn::SpeakerTurn;

const SPEAKERS_JSON: &str = "speakers.json";

#[derive(Debug, Clone, Default, PartialEq)]
pub struct SavedSpeakers {
    pub names: BTreeMap<u32, String>,
    pub turns: Vec<SpeakerTurn>,
}

impl SavedSpeakers {
    /// The name shown for `speaker`: its name, else `S<n>`.
    pub fn label(&self, speaker: u32) -> String {
        self.names
            .get(&speaker)
            .filter(|name| !name.is_empty())
            .cloned()
            .unwrap_or_else(|| format!("S{speaker}"))
    }

    /// Each speaker with its name ("" when unnamed) and seconds of speech.
    pub fn chips(&self) -> Vec<(u32, String, f64)> {
        let mut speech: BTreeMap<u32, f64> = BTreeMap::new();
        for turn in &self.turns {
            *speech.entry(turn.speaker).or_default() += turn.end - turn.start;
        }
        speech
            .into_iter()
            .map(|(speaker, seconds)| {
                let name = self.names.get(&speaker).cloned().unwrap_or_default();
                (speaker, name, seconds)
            })
            .collect()
    }
}

fn read_json(path: &Path) -> Result<(String, Value), String> {
    let text =
        std::fs::read_to_string(path).map_err(|e| format!("Cannot read {SPEAKERS_JSON}: {e}"))?;
    let value =
        serde_json::from_str(&text).map_err(|e| format!("Cannot parse {SPEAKERS_JSON}: {e}"))?;
    Ok((text, value))
}

/// The session's speakers. None: the session has no `speakers.json`.
pub fn load(session_dir: &Path) -> Result<Option<SavedSpeakers>, String> {
    transaction::recover_if_needed(session_dir)?;
    let path = session_dir.join(SPEAKERS_JSON);
    if !path.is_file() {
        return Ok(None);
    }
    let (_, json) = read_json(&path)?;
    parse(&json).map(Some)
}

fn parse(json: &Value) -> Result<SavedSpeakers, String> {
    let names = json
        .get("names")
        .and_then(Value::as_object)
        .map(|names| {
            names
                .iter()
                .filter_map(|(key, name)| Some((key.parse().ok()?, name.as_str()?.to_string())))
                .collect()
        })
        .unwrap_or_default();
    let turns = match json.get("turns") {
        Some(turns) => serde_json::from_value(turns.clone())
            .map_err(|e| format!("Cannot parse {SPEAKERS_JSON}: {e}"))?,
        None => Vec::new(),
    };
    Ok(SavedSpeakers { names, turns })
}

/// Legacy transcripts contain display labels only. A label must identify one speaker,
/// even after a name is cleared and the default S<n> becomes visible again.
pub fn validate_label(
    speaker: u32,
    name: &str,
    names: impl IntoIterator<Item = (u32, impl AsRef<str>)>,
) -> Result<(), String> {
    if name.contains(['\n', '\r']) || name.contains(": ") {
        return Err(
            "A speaker name must fit on one line and cannot contain the label separator".into(),
        );
    }
    if let Some(id) = name.strip_prefix('S').and_then(|n| n.parse::<u32>().ok())
        && id != speaker
        && name == format!("S{id}")
    {
        return Err(format!("S{id} is reserved for that speaker"));
    }
    let label = if name.is_empty() {
        format!("S{speaker}")
    } else {
        name.to_owned()
    };
    for (other, other_name) in names {
        if other != speaker && other_name.as_ref() == label {
            return Err(format!("S{other} already uses this name"));
        }
    }
    Ok(())
}

fn check_existing(saved: &SavedSpeakers) -> Result<(), String> {
    let ids: BTreeSet<_> = saved
        .names
        .keys()
        .copied()
        .chain(saved.turns.iter().map(|t| t.speaker))
        .collect();
    let mut labels = BTreeSet::new();
    for id in ids {
        let label = saved.label(id);
        if !labels.insert(label.clone()) || label.contains(": ") || label.contains(['\r', '\n']) {
            return Err(
                "Existing speaker labels are ambiguous. The transcript was left unchanged.".into(),
            );
        }
    }
    Ok(())
}

/// Name `speaker` in `speakers.json` (its other keys stay) and in each line of the
/// labeled transcript that starts with its old label.
pub fn rename(session_dir: &Path, speaker: u32, name: &str) -> Result<SavedSpeakers, String> {
    let _lock = transaction::lock(session_dir)?;
    let (previous, mut json) = read_json(&session_dir.join(SPEAKERS_JSON))?;
    let saved = parse(&json)?;
    check_existing(&saved)?;
    validate_label(
        speaker,
        name,
        saved.names.iter().map(|(&id, name)| (id, name)),
    )?;
    let old_label = saved.label(speaker);
    let Some(object) = json.as_object_mut() else {
        return Err(format!("{SPEAKERS_JSON} is not an object"));
    };
    let names = object
        .entry("names")
        .or_insert_with(|| Value::Object(serde_json::Map::new()));
    let Some(names) = names.as_object_mut() else {
        return Err(format!("{SPEAKERS_JSON}: names is not an object"));
    };
    // An empty name clears the speaker's name: the label is `S<n>` again.
    let new_label = match name.is_empty() {
        true => {
            names.remove(&speaker.to_string());
            format!("S{speaker}")
        }
        false => {
            names.insert(speaker.to_string(), Value::String(name.to_string()));
            name.to_string()
        }
    };
    let text = serde_json::to_string_pretty(&json).map_err(|e| e.to_string())?;
    let transcript = match std::fs::read_to_string(session_dir.join(SPEAKER_TRANSCRIPT)) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(format!("Cannot read {SPEAKER_TRANSCRIPT}: {e}")),
    };
    let relabeled = transcript
        .as_deref()
        .map(|original| {
            let plain = TRANSCRIPT
                .resolve(session_dir)
                .map(std::fs::read_to_string)
                .transpose()
                .map_err(|e| format!("Cannot read the original transcript: {e}"))?;
            relabel_transcript(original, plain.as_deref(), &old_label, &new_label)
        })
        .transpose()?;
    transaction::save(
        session_dir,
        previous,
        &text,
        transcript.as_deref().zip(relabeled.as_deref()),
    )
    .map_err(|e| format!("Cannot save the speaker rename: {e}"))?;
    parse(&json)
}

/// When a plain transcript exists, removing a real label must reproduce its line.
/// Legacy sessions with only a labeled transcript still use their original labels.
fn relabel_transcript(
    text: &str,
    plain: Option<&str>,
    old: &str,
    new: &str,
) -> Result<String, String> {
    let from = format!("] {old}: ");
    let to = format!("] {new}: ");
    let mut source = plain.map(str::lines);
    text.split_inclusive('\n')
        .map(|line| {
            let original = source.as_mut().and_then(Iterator::next);
            if line.starts_with('[')
                && let Some(at) = line.find("] ")
                && let Some(words) = line[at..].strip_prefix(&from)
            {
                if plain.is_some() {
                    if original == line.lines().next() {
                        return Ok(line.to_string());
                    }
                    let speech = format!("{}] {words}", &line[..at]);
                    if original != speech.lines().next() {
                        return Err(
                            "The plain and labeled transcripts disagree. No files were changed."
                                .into(),
                        );
                    }
                }
                return Ok(format!("{}{to}{words}", &line[..at]));
            }
            Ok(line.to_string())
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join(SPEAKERS_JSON),
            r#"{"names": {}, "turns": [{"start": 0.0, "end": 4.0, "speaker": 1}, {"start": 5.0, "end": 6.0, "speaker": 2}]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.path().join(SPEAKER_TRANSCRIPT),
            "[00:00:00] S1: hello S2: not a label\n[00:00:05] S2: hi\nloose line\n",
        )
        .unwrap();
        dir
    }

    #[test]
    fn a_rename_names_the_speaker_in_both_files_and_twice_works() {
        let dir = session();
        let saved = rename(dir.path(), 2, "Andy").unwrap();
        assert_eq!(saved.label(2), "Andy");
        assert_eq!(saved.turns.len(), 2);
        let text = std::fs::read_to_string(dir.path().join(SPEAKER_TRANSCRIPT)).unwrap();
        assert_eq!(
            text,
            "[00:00:00] S1: hello S2: not a label\n[00:00:05] Andy: hi\nloose line\n"
        );
        rename(dir.path(), 2, "安迪").unwrap();
        let text = std::fs::read_to_string(dir.path().join(SPEAKER_TRANSCRIPT)).unwrap();
        assert!(text.contains("[00:00:05] 安迪: hi\n"), "{text}");
        let json = std::fs::read_to_string(dir.path().join(SPEAKERS_JSON)).unwrap();
        assert!(json.contains("\"2\": \"安迪\""), "{json}");
    }

    #[test]
    fn an_empty_name_clears_the_speaker_in_both_files() {
        let dir = session();
        rename(dir.path(), 2, "Andy").unwrap();
        let saved = rename(dir.path(), 2, "").unwrap();
        assert_eq!(saved.label(2), "S2");
        let text = std::fs::read_to_string(dir.path().join(SPEAKER_TRANSCRIPT)).unwrap();
        assert!(text.contains("[00:00:05] S2: hi\n"), "{text}");
        let json = std::fs::read_to_string(dir.path().join(SPEAKERS_JSON)).unwrap();
        assert!(!json.contains("\"2\""), "{json}");
    }

    fn pair(dir: &Path) -> [String; 2] {
        [SPEAKERS_JSON, SPEAKER_TRANSCRIPT]
            .map(|file| std::fs::read_to_string(dir.join(file)).unwrap())
    }

    #[test]
    fn a_collision_cannot_change_the_other_speaker_and_clearing_frees_a_name() {
        let dir = session();
        let dir = dir.path();
        rename(dir, 1, "Alex").unwrap();
        let saved = pair(dir);
        for name in ["Alex", "S1", "Alex: manager", "one\ntwo"] {
            assert!(rename(dir, 2, name).is_err());
            assert_eq!(pair(dir), saved);
        }
        assert!(rename(dir, 1, "S2").is_err());
        rename(dir, 1, "").unwrap();
        rename(dir, 2, "Alex").unwrap();
        rename(dir, 1, "Bob").unwrap();
        assert_eq!(
            pair(dir)[1],
            "[00:00:00] Bob: hello S2: not a label\n[00:00:05] Alex: hi\nloose line\n"
        );
    }

    #[test]
    fn ambiguous_old_labels_stop_before_either_file_changes() {
        for names in [r#"{"1":"Alex","2":"Alex"}"#, r#"{"1":"S2"}"#] {
            let dir = session();
            let dir = dir.path();
            let [json, transcript] = pair(dir);
            let old = if names.contains("Alex") { "Alex" } else { "S2" };
            std::fs::write(dir.join(SPEAKERS_JSON), json.replace("{}", names)).unwrap();
            std::fs::write(
                dir.join(SPEAKER_TRANSCRIPT),
                transcript
                    .replace(" S1:", &format!(" {old}:"))
                    .replace("] S2:", &format!("] {old}:")),
            )
            .unwrap();
            let before = pair(dir);
            assert!(rename(dir, 1, "Bob").unwrap_err().contains("ambiguous"));
            assert_eq!(pair(dir), before);
        }
    }

    #[test]
    fn unlabelled_words_that_look_like_a_name_are_preserved() {
        let dir = session();
        let dir = dir.path();
        std::fs::write(
            dir.join(TRANSCRIPT.name),
            "[00:00:00] hello\n[00:00:05] S1: spoken words\n",
        )
        .unwrap();
        std::fs::write(
            dir.join(SPEAKER_TRANSCRIPT),
            "[00:00:00] S1: hello\n[00:00:05] S1: spoken words\n",
        )
        .unwrap();
        rename(dir, 1, "Bob").unwrap();
        assert_eq!(
            pair(dir)[1],
            "[00:00:00] Bob: hello\n[00:00:05] S1: spoken words\n"
        );
    }

    #[test]
    fn a_missing_plain_chunk_cannot_turn_spoken_words_into_a_label() {
        let dir = session();
        let dir = dir.path();
        // A failed append can leave the plain file one chunk behind the
        // labeled transcript, which the recorder rebuilds from memory.
        std::fs::write(dir.join(TRANSCRIPT.name), "[00:00:00] hello\n").unwrap();
        std::fs::write(
            dir.join(SPEAKER_TRANSCRIPT),
            "[00:00:00] S1: hello\n[00:00:05] S1: spoken words\n",
        )
        .unwrap();
        let before = pair(dir);
        assert!(rename(dir, 1, "Bob").is_err());
        assert_eq!(pair(dir), before);
    }

    #[test]
    fn an_unreadable_transcript_does_not_advance_the_names() {
        let dir = session();
        let dir = dir.path();
        let [json, transcript] = pair(dir);
        let file = dir.join(SPEAKER_TRANSCRIPT);
        std::fs::remove_file(&file).unwrap();
        std::fs::create_dir(&file).unwrap();
        assert!(rename(dir, 2, "Bob").is_err());
        assert_eq!(
            std::fs::read_to_string(dir.join(SPEAKERS_JSON)).unwrap(),
            json
        );
        std::fs::remove_dir(&file).unwrap();
        std::fs::write(file, transcript).unwrap();
        rename(dir, 2, "Bob").unwrap();
        assert!(pair(dir)[1].contains("] Bob: hi"));
    }

    #[test]
    fn chips_add_up_each_speakers_talk_time() {
        let saved = load(session().path()).unwrap().unwrap();
        assert_eq!(
            saved.chips(),
            [(1, String::new(), 4.0), (2, String::new(), 1.0)]
        );
    }

    #[test]
    fn no_speakers_file_is_none_and_a_broken_one_says_so() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(load(dir.path()).unwrap(), None);
        std::fs::write(dir.path().join(SPEAKERS_JSON), "{").unwrap();
        assert!(
            load(dir.path())
                .unwrap_err()
                .starts_with("Cannot parse speakers.json")
        );
        assert!(rename(dir.path(), 1, "x").is_err());
    }
}
