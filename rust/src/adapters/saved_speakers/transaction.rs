//! Serialize saved-session edits and recover a rename interrupted between the two files.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tempfile::NamedTempFile;

use super::{SPEAKER_TRANSCRIPT, SPEAKERS_JSON};

const PENDING: &str = ".speaker-rename.pending";

pub(super) fn lock(dir: &Path) -> Result<File, String> {
    let file = File::options()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(dir.join(".speaker-rename.lock"))
        .map_err(|e| format!("Cannot open the speaker lock: {e}"))?;
    file.try_lock()
        .map_err(|e| format!("Cannot lock speakers: {e}"))?;
    recover(dir).map_err(|e| format!("Cannot recover the previous speaker rename: {e}"))?;
    Ok(file)
}

pub(super) fn recover_if_needed(dir: &Path) -> Result<(), String> {
    if dir.join(PENDING).try_exists().map_err(|e| e.to_string())? {
        let _lock = lock(dir)?;
    }
    Ok(())
}

#[derive(Deserialize, Serialize)]
struct Pending {
    previous_json: String,
    next_json_hash: [u8; 32],
    previous_text_hash: [u8; 32],
    next_text_hash: [u8; 32],
}

fn hash(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

fn stage(dir: &Path, bytes: &[u8]) -> io::Result<NamedTempFile> {
    let mut file = NamedTempFile::new_in(dir)?;
    file.write_all(bytes)?;
    file.as_file().sync_all()?;
    Ok(file)
}

fn sync_dir(dir: &Path) -> io::Result<()> {
    #[cfg(unix)]
    File::open(dir)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}

fn recover(dir: &Path) -> io::Result<()> {
    let pending = dir.join(PENDING);
    if !pending.try_exists()? {
        return Ok(());
    }
    let record: Pending = serde_json::from_slice(&fs::read(&pending)?)?;
    let json_path = dir.join(SPEAKERS_JSON);
    let json = fs::read(&json_path)?;
    let transcript = hash(&fs::read(dir.join(SPEAKER_TRANSCRIPT))?);
    let installed = hash(&json) == record.next_json_hash;
    if transcript == record.previous_text_hash && installed {
        // Metadata was published first. Undo it so retry still knows the old label.
        stage(dir, record.previous_json.as_bytes())?.persist(json_path)?;
        sync_dir(dir)?;
    } else if !(transcript == record.next_text_hash && installed
        || transcript == record.previous_text_hash && json == record.previous_json.as_bytes())
    {
        return Err(io::Error::other(
            "Speaker files changed outside the interrupted rename",
        ));
    }
    fs::remove_file(pending)?;
    sync_dir(dir)
}

/// Stage both outputs before touching either live file. The transcript commits the pair.
pub(super) fn save(
    dir: &Path,
    previous_json: String,
    next_json: &str,
    transcript: Option<(&str, &str)>,
) -> io::Result<()> {
    let json = stage(dir, next_json.as_bytes())?;
    let Some((old, new)) = transcript.filter(|(old, new)| old != new) else {
        json.persist(dir.join(SPEAKERS_JSON))?;
        return sync_dir(dir);
    };
    let text = stage(dir, new.as_bytes())?;
    let record = Pending {
        previous_json,
        next_json_hash: hash(next_json.as_bytes()),
        previous_text_hash: hash(old.as_bytes()),
        next_text_hash: hash(new.as_bytes()),
    };
    stage(dir, &serde_json::to_vec(&record)?)?.persist(dir.join(PENDING))?;
    sync_dir(dir)?;
    let publish = || -> io::Result<()> {
        json.persist(dir.join(SPEAKERS_JSON))?;
        sync_dir(dir)?;
        text.persist(dir.join(SPEAKER_TRANSCRIPT))?;
        sync_dir(dir)
    };
    let result = publish();
    recover(dir)?;
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapters::saved_speakers::{load, rename};

    #[test]
    fn reopening_at_each_publication_boundary_undoes_only_an_incomplete_rename() {
        let old = r#"{"names":{"1":"Alex"}}"#;
        let new = r#"{"names":{"1":"Bob"}}"#;
        let before = "[00:00:00] Alex: hi\n";
        let after = "[00:00:00] Bob: hi\n";
        for (json, text, expected) in [
            (old, before, "Alex"),
            (new, before, "Alex"),
            (new, after, "Bob"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            let dir = dir.path();
            fs::write(dir.join(SPEAKERS_JSON), json).unwrap();
            fs::write(dir.join(SPEAKER_TRANSCRIPT), text).unwrap();
            let record = Pending {
                previous_json: old.into(),
                next_json_hash: hash(new.as_bytes()),
                previous_text_hash: hash(before.as_bytes()),
                next_text_hash: hash(after.as_bytes()),
            };
            fs::write(dir.join(PENDING), serde_json::to_vec(&record).unwrap()).unwrap();
            assert_eq!(load(dir).unwrap().unwrap().label(1), expected);
            assert!(!dir.join(PENDING).exists());
            assert_eq!(
                fs::read_to_string(dir.join(SPEAKER_TRANSCRIPT)).unwrap(),
                text
            );
            rename(dir, 1, "Chris").unwrap();
            assert_eq!(
                fs::read_to_string(dir.join(SPEAKER_TRANSCRIPT)).unwrap(),
                "[00:00:00] Chris: hi\n"
            );
        }
    }
}
