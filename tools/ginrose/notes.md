- Fixes the crash in games that show ads: Roblox's ad view sets `allowsLinkPreview`, which Rosemary's WKWebView did not have. The fix is Archie's, from upstream Rosemary.
- DLSS (experimental), in the modes that draw fewer pixels: outlines around characters are drawn where the characters are, instead of toward a corner of the screen.

Neither has been seen working in a game yet, because we could not make them happen at will. If a game with ads still crashes, or an outline is still out of place, please open an issue with the name of the game: https://github.com/nunreasonable/ginrose/issues

NVIDIA DLSS belongs to NVIDIA. Ginrose is not affiliated with NVIDIA or endorsed by it.
