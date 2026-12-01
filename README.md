# DiTLoCo project page

A minimal, single-column project page: plain HTML and CSS, no framework, no external fonts or scripts. The folder is self-contained and can be pushed as the root of its own repository.

**Status: initial version.** The current content uses figures and photos from the paper's `img/` folder as a starting point. Videos and other material that are not part of the paper will be added later; the layout already has slots for them (see below), and sections can be extended or reorganized freely.

## Files

| File | Purpose |
|---|---|
| `index.html` | Page content: title, authors, links, teaser, abstract, method, results, BibTeX |
| `style.css` | All styling; colors and widths are CSS variables at the top. Dark mode follows the system setting. |
| `assets/` | Images, converted from the paper's `img/` folder (see below) |

### Assets

| File | Source in the paper's `img/` folder | Used in |
|---|---|---|
| `teaser.jpg` | `gravel_cropped.jpg` (resized) | Teaser |
| `robot_diagram.jpg` | `orpheus_diagram_cropped.pdf` | Method |
| `sim_robot.png` | `orpheus_simulated_cropped.png` | Method |
| `sim_terrain.jpg` | `randomized_terrain.png` | Method |
| `sim_wheel_scatter.png` | `simulation_wheels_scatter.pdf` | Results: simulation |
| `errors_hills.png`, `errors_rotations.png` | `hills_up_stats_cropped.pdf`, `rotations_stats_cropped.pdf` | Results: tracking errors |
| `hill_sequence_profile.png` | `hills1_hill_sequence_forward_cropped.pdf` | Results |
| `rotation_wheel_profiles.png` | `rotations_small_grass_cw_wheels1_cropped.pdf` | Results |
| `terrain_*.jpg` | `hill_short.jpg`, `hill_sequence_cropped.jpg`, `hill_long_cropped.jpg`, `concrete.jpg`, `gravel_cropped.jpg`, `grass.jpg` (resized) | Results: terrains |
| `circles_on_hill.png` | `circles_gps1.pdf` | Results |
| `autonomy_paths.jpg` | `autonomy_gps1.pdf` | Results |

Photos were resized to at most 900–1800 px and saved as JPEG; plots were rendered from the PDFs and saved as palette PNGs. The total size is about 3 MB.

**To be added:** experiment videos and other material beyond the paper, and the overview figure once it is finished. Commented slots for a teaser video and a results video grid (local MP4 or YouTube embed) are in `index.html`; add further sections in the same pattern (`<section>` with an `<h2>`, figures with `class="media"`, captions with `class="caption"`).

## Editing

- Replace every `href="#"` with the real links (paper, arXiv, video, code, author pages); delete buttons you don't need.
- Replace the BibTeX arXiv number once available, and add the overview figure to the Method section when it is finished.
- Keep local videos small (H.264 MP4, a few MB each). Host long videos on YouTube and use the commented embed blocks.
- Preview locally by opening `index.html` in a browser, or run `python3 -m http.server` in this folder and open `http://localhost:8000`.

## Publishing on GitHub Pages

1. Push the contents of this folder as the root of the repository.
2. In **Settings → Pages**, set "Deploy from a branch", branch `main`, folder `/`.
3. The page appears at `https://<username>.github.io/<repository>/`.
4. Fill in `og:image` and `og:url` in the `<head>` for link previews.

On a free GitHub account, Pages sites are public. Keep Pages disabled (or preview locally) until the day you submit the paper and post the preprint.

## Origin and attribution

The HTML and CSS were written from scratch for this page and contain no code from other project pages (LION, DDiffPG, Nerfies or others). No attribution is required. The footer contains an optional, commented-out line to credit the general style:

```html
<!-- <p>Page style inspired by the <a href="https://supersglzc.github.io/projects/ddiffpg/">DDiffPG project page</a>.</p> -->
```
