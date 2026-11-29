"""The Rust build the launcher runs. `scripts/pin_rust_release.py <tag>` writes this file.

TAG None means no release is pinned: the launcher exits with the setup.sh line.
"""

TAG: str | None = 'v0.7.0'

# (platform.system(), platform.machine()) -> (release asset name, SHA-256 of the asset)
ASSETS: dict[tuple[str, str], tuple[str, str]] = {
    ('Darwin', 'arm64'): (
        'lazy-take-notes-arm64-macos.tar.gz',
        'eb49b4d07b8b290bf4035b98b73dc524ead935cadc91d71a1af822d5cb286964',
    ),
    ('Linux', 'aarch64'): (
        'lazy-take-notes-arm64-linux.tar.gz',
        '5d15c347d45789ffb9bf94ee432bc8dc9dd00ce1ed5fc9d8daf74a9f3ce656ca',
    ),
    ('Linux', 'x86_64'): (
        'lazy-take-notes-x86_64-linux.tar.gz',
        '99600fb80ed978d94f8fa1a7be478875657ec31c84279c27029f537a9911f4f5',
    ),
    ('Windows', 'AMD64'): (
        'lazy-take-notes-x86_64-windows.zip',
        'c40b4b86287e08859155e4861f491882a5ac55bca40e06fbf514498d5b236cba',
    ),
}
