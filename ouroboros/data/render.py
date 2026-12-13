"""Render molecules to images with randomized drawing style, and derive labels FROM the drawing.

Label integrity strategy
------------------------
The label is not copied from the source SMILES. It is re-derived from what is drawn:

    mol --2D coords + wedge/hash assignment--> [optional mirror of coordinates]
        --> MolBlock (coords + wedge flags) --> RDKit re-perceives stereo --> label SMILES

The very same MolBlock-derived molecule is what gets drawn (``useMolBlockWedging``), so the
picture, the wedges and the label cannot disagree. For an unmirrored drawing the label must equal
the canonical source SMILES (checked by the generator; mismatches are dropped and counted). For a
mirrored drawing the label becomes the enantiomer, which is what the mirror test verifies.

Geometry of the canvas
----------------------
The molecule is drawn into a centred square of side ``floor(size / sqrt(2))`` so that the drawn
content lies inside the inscribed circle of the ``size x size`` canvas. Any rotation of the final
image about its centre therefore never crops the molecule (needed for rotation augmentation and
the rotation sweep).
"""

from __future__ import annotations

import io
import math
import random
import threading
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Geometry import Point2D, Point3D

from ouroboros.labels import labelled_smiles, set_draw_labels

_COORDGEN_LOCK = threading.Lock()


def _font_dir() -> Path | None:
    try:
        import matplotlib
    except ModuleNotFoundError:
        return None
    return Path(matplotlib.__file__).parent / "mpl-data" / "fonts" / "ttf"


# Fonts shipped with matplotlib, so the same set exists locally and on Colab.
# "" means RDKit's built-in font.
FONT_NAMES = [
    "",
    "DejaVuSans.ttf",
    "DejaVuSans-Bold.ttf",
    "DejaVuSans-Oblique.ttf",
    "DejaVuSerif.ttf",
    "DejaVuSerif-Bold.ttf",
    "DejaVuSansMono.ttf",
    "STIXGeneral.ttf",
    "STIXGeneralBol.ttf",
    "cmss10.ttf",
]
PALETTES = ["bw", "default", "cdk", "avalon"]


@dataclass
class RenderStyle:
    font: str = ""
    bond_line_width: float = 2.0
    bond_length: float = 25.0  # px at the inner-canvas scale; shrunk automatically if too big
    font_scale: float = 0.6  # RDKit baseFontSize
    palette: str = "bw"
    explicit_methyl: bool = False
    comic: bool = False
    multiple_bond_offset: float = 0.15
    label_padding: float = 0.0
    coordgen: bool = False  # 2D layout engine: CoordGen vs RDKit depictor
    # post-processing (applied to the rasterized image)
    blur: float = 0.0  # Gaussian radius in px, 0 = off
    noise_std: float = 0.0  # additive Gaussian noise, in [0, 1] intensity units
    salt_pepper: float = 0.0  # fraction of pixels flipped
    real_style: bool = False
    handdrawn: bool = False
    jpeg_quality: int = 0  # 0 = no JPEG round-trip

    def to_dict(self) -> dict:
        return asdict(self)


def sample_style(rng: random.Random) -> RenderStyle:
    """Draw a random style. Ranges are chosen to span typical publication / patent drawings."""
    return RenderStyle(
        font=rng.choice(FONT_NAMES),
        bond_line_width=rng.uniform(1.0, 4.0),
        bond_length=rng.uniform(18.0, 40.0),
        font_scale=rng.uniform(0.45, 0.9),
        palette=rng.choices(PALETTES, weights=[0.55, 0.25, 0.1, 0.1])[0],
        explicit_methyl=rng.random() < 0.15,
        comic=rng.random() < 0.1,
        multiple_bond_offset=rng.uniform(0.1, 0.25),
        label_padding=rng.uniform(0.0, 0.15),
        coordgen=rng.random() < 0.5,
        blur=rng.uniform(0.3, 1.2) if rng.random() < 0.3 else 0.0,
        noise_std=rng.uniform(0.01, 0.08) if rng.random() < 0.3 else 0.0,
        salt_pepper=rng.uniform(0.0005, 0.005) if rng.random() < 0.15 else 0.0,
        jpeg_quality=rng.randint(30, 90) if rng.random() < 0.3 else 0,
    )


@dataclass
class Rendered:
    image: Image.Image  # mode "L", size x size
    label: str  # canonical isomeric SMILES re-derived from the drawing
    molblock: str  # exactly what was drawn (coords + wedges)


def depict(mol: Chem.Mol, style: RenderStyle, mirror: bool = False) -> Chem.Mol:
    """Return the molecule to draw: 2D coords, kekulized, wedges assigned, re-read from MolBlock.

    With ``mirror=True`` the 2D coordinates are reflected (x -> -x) while wedge/hash flags are
    kept, i.e. exactly what a mirrored drawing shows. Stereo is then re-perceived from the
    mirrored drawing, which inverts every tetrahedral center (E/Z is unchanged by a reflection).
    """
    m = Chem.Mol(mol)
    with _COORDGEN_LOCK:
        rdDepictor.SetPreferCoordGen(style.coordgen)
        try:
            rdDepictor.Compute2DCoords(m)
        finally:
            rdDepictor.SetPreferCoordGen(False)
    m = rdMolDraw2D.PrepareMolForDrawing(m, kekulize=True, addChiralHs=True, wedgeBonds=True)
    if mirror:
        conf = m.GetConformer()
        for i in range(m.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, Point3D(-p.x, p.y, p.z))
    mb = Chem.MolToMolBlock(m, kekulize=True)
    drawn = Chem.MolFromMolBlock(mb, sanitize=True, removeHs=False)
    if drawn is None:
        raise ValueError("MolBlock round-trip failed")
    set_draw_labels(drawn)
    return drawn


def label_of(drawn: Chem.Mol) -> str:
    return labelled_smiles(Chem.RemoveHs(drawn))


def _ring_centre_bonds(drawn: Chem.Mol, ring_attachments) -> list[tuple]:
    """``(start, end, label_pos, label)`` in molecule coordinates for each ``<r>K:LABEL</r>``.

    The bond starts near the centroid of the smallest ring containing atom ``K`` and leaves the
    ring through the midpoint of the ring bond whose outside is least crowded.
    """
    if not ring_attachments:
        return []
    Chem.GetSSSR(drawn)
    rings = drawn.GetRingInfo().AtomRings()
    xy = np.asarray(drawn.GetConformer().GetPositions())[:, :2]
    out = []
    for k, label in ring_attachments:
        containing = [r for r in rings if k in r]
        if not containing:
            raise ValueError(f"ring attachment atom {k} is not in a ring")
        ring = min(containing, key=len)
        c = xy[list(ring)].mean(axis=0)
        best = None
        for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
            u = 0.5 * (xy[a] + xy[b]) - c
            # prefer C-C ring bonds (no atom label next to the crossing), then the most room
            carbon = all(drawn.GetAtomWithIdx(i).GetAtomicNum() == 6 for i in (a, b))
            score = (carbon, round(float(np.linalg.norm(xy - (c + 2.3 * u), axis=1).min()), 6))
            if best is None or score > best[0]:
                best = (score, u)
        u = best[1]
        out.append((c + 0.25 * u, c + 1.9 * u, c + 2.3 * u, label))
    return out


def _draw(
    drawn: Chem.Mol, style: RenderStyle, inner: int, ring_attachments=()
) -> Image.Image:
    d = rdMolDraw2D.MolDraw2DCairo(inner, inner)
    o = d.drawOptions()
    o.prepareMolsBeforeDrawing = False
    o.useMolBlockWedging = True
    o.bondLineWidth = style.bond_line_width
    o.scaleBondWidth = False
    o.fixedBondLength = style.bond_length
    o.baseFontSize = style.font_scale
    o.explicitMethyl = style.explicit_methyl
    o.comicMode = style.comic
    o.multipleBondOffset = style.multiple_bond_offset
    o.additionalAtomLabelPadding = style.label_padding
    o.padding = 0.03
    o.addStereoAnnotation = False  # never leak CIP labels into the image
    o.includeChiralFlagLabel = False
    if style.font:
        fdir = _font_dir()
        if fdir is not None and (fdir / style.font).is_file():
            o.fontFile = str(fdir / style.font)
    {
        "bw": o.useBWAtomPalette,
        "default": o.useDefaultAtomPalette,
        "cdk": o.useCDKAtomPalette,
        "avalon": o.useAvalonAtomPalette,
    }[style.palette]()
    mol = Chem.Mol(drawn)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    extra = _ring_centre_bonds(drawn, ring_attachments)
    if extra:  # widen the scale so the ring-centre bonds and their labels stay on the canvas
        pts = np.vstack([np.asarray(mol.GetConformer().GetPositions())[:, :2],
                         *[e[2] for e in extra]])
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        d.SetScale(inner, inner, Point2D(*lo), Point2D(*hi), mol)
    d.DrawMolecule(mol)
    for start, end, pos, label in extra:
        d.SetColour((0.0, 0.0, 0.0))
        d.DrawLine(Point2D(*start), Point2D(*end))
        d.DrawString(label, Point2D(*pos))
    d.FinishDrawing()
    return Image.open(io.BytesIO(d.GetDrawingText())).convert("L")


def postprocess(img: Image.Image, style: RenderStyle, rng: np.random.Generator) -> Image.Image:
    """Blur -> additive noise / salt-and-pepper -> JPEG round-trip (each only if enabled)."""
    if style.blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(style.blur))
    if style.noise_std > 0 or style.salt_pepper > 0:
        a = np.asarray(img, dtype=np.float32) / 255.0
        if style.noise_std > 0:
            a = a + rng.normal(0.0, style.noise_std, a.shape).astype(np.float32)
        if style.salt_pepper > 0:
            flip = rng.random(a.shape) < style.salt_pepper
            a[flip] = rng.integers(0, 2, int(flip.sum())).astype(np.float32)
        img = Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), mode="L")
    if style.jpeg_quality > 0:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=style.jpeg_quality)
        img = Image.open(io.BytesIO(buf.getvalue())).convert("L")
    if style.real_style:
        from ouroboros.data.augment import scan_augment
        img = scan_augment(img, rng, morphology=int(rng.choice([-1, 0, 0, 0, 1])),
                           threshold=int(rng.integers(150, 220)) if rng.random() < .3 else 0)
    if style.handdrawn:
        from ouroboros.data.augment import handdrawn_augment
        img = handdrawn_augment(
            img,
            rng,
            wobble=float(rng.uniform(0.9, 2.0)),
            jitter=float(rng.uniform(0.25, 0.55)),
            width_var=float(rng.uniform(0.35, 0.65)),
            ink_var=float(rng.uniform(0.15, 0.35)),
            paper_noise=float(rng.uniform(3.0, 7.5)),
            blur=float(rng.uniform(0.2, 0.55)),
        )
    return img


def render(
    mol: Chem.Mol,
    style: RenderStyle,
    size: int = 384,
    mirror: bool = False,
    seed: int = 0,
    apply_postprocess: bool = True,
    ring_attachments=(),
) -> Rendered:
    """Render ``mol`` to a ``size x size`` grayscale image, inside the inscribed circle.

    ``ring_attachments`` are ``(atom_index, label)`` pairs (``<r>K:LABEL</r>`` of
    ``ouroboros.data.extended_smiles``); each is drawn as a bond from the ring centre to the label.
    They are not part of ``label``, which stays the drawn core.
    """
    drawn = depict(mol, style, mirror=mirror)
    inner = int(math.floor(size / math.sqrt(2)))
    inner -= inner % 2  # keep the paste offset integral and the layout symmetric
    canvas = Image.new("L", (size, size), 255)
    off = (size - inner) // 2
    canvas.paste(_draw(drawn, style, inner, ring_attachments), (off, off))
    # With apply_postprocess=False the clean drawing is returned; applying
    # postprocess(img, style, np.random.default_rng(seed)) later gives a bit-identical result.
    # Shards store clean drawings (5x smaller) and the loader applies the degradation.
    img = postprocess(canvas, style, np.random.default_rng(seed)) if apply_postprocess else canvas
    return Rendered(image=img, label=label_of(drawn), molblock=Chem.MolToMolBlock(drawn))


def encode_png(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=False, compress_level=6)
    return buf.getvalue()


def extract_stereo_keypoints(
    drawn: Chem.Mol, style: RenderStyle | None = None, size: int = 384
) -> dict[str, list[tuple[float, float]]]:
    """Return normalized ``(x, y)`` canvas coordinates in ``[0, 1]`` for 2D stereo supervision.

    Channels match ``ouroboros.encoder.stereo_head.STEREO_CHANNELS``:
      * ``chiral_R``: CIP ``(R)`` tetrahedral centers
      * ``chiral_S``: CIP ``(S)`` tetrahedral centers
      * ``wedge_dash_bond``: midpoints of solid-wedge or dashed-hash bonds
      * ``ez_double_bond``: midpoints of stereogenic ``(E)/(Z)`` double bonds
    """
    from rdkit.Chem import rdCIPLabeler

    style = style or RenderStyle()
    inner = int(math.floor(size / math.sqrt(2)))
    inner -= inner % 2
    off = (size - inner) // 2

    d = rdMolDraw2D.MolDraw2DCairo(inner, inner)
    o = d.drawOptions()
    o.prepareMolsBeforeDrawing = False
    o.useMolBlockWedging = True
    o.bondLineWidth = style.bond_line_width
    o.scaleBondWidth = False
    o.fixedBondLength = style.bond_length
    o.baseFontSize = style.font_scale
    o.explicitMethyl = style.explicit_methyl
    o.comicMode = style.comic
    o.multipleBondOffset = style.multiple_bond_offset
    o.additionalAtomLabelPadding = style.label_padding
    o.padding = 0.03
    o.addStereoAnnotation = False
    o.includeChiralFlagLabel = False
    if style.font:
        fdir = _font_dir()
        if fdir is not None and (fdir / style.font).is_file():
            o.fontFile = str(fdir / style.font)
    mol_draw = Chem.Mol(drawn)
    Chem.Kekulize(mol_draw, clearAromaticFlags=True)
    d.DrawMolecule(mol_draw)
    d.FinishDrawing()

    def _norm_xy(atom_idx: int) -> tuple[float, float]:
        pt = d.GetDrawCoords(atom_idx)
        return (
            min(max((off + float(pt.x)) / size, 0.0), 1.0),
            min(max((off + float(pt.y)) / size, 0.0), 1.0),
        )

    cip_mol = Chem.Mol(drawn)
    rdCIPLabeler.AssignCIPLabels(cip_mol)

    out: dict[str, list[tuple[float, float]]] = {
        "chiral_R": [],
        "chiral_S": [],
        "wedge_dash_bond": [],
        "ez_double_bond": [],
    }
    for atom in cip_mol.GetAtoms():
        if atom.HasProp("_CIPCode"):
            code = atom.GetProp("_CIPCode").upper()
            if code == "R":
                out["chiral_R"].append(_norm_xy(atom.GetIdx()))
            elif code == "S":
                out["chiral_S"].append(_norm_xy(atom.GetIdx()))

    wedge_dirs = (Chem.BondDir.BEGINWEDGE, Chem.BondDir.BEGINDASH)
    ez_types = (
        Chem.BondStereo.STEREOCIS,
        Chem.BondStereo.STEREOTRANS,
        Chem.BondStereo.STEREOE,
        Chem.BondStereo.STEREOZ,
    )
    for bond in cip_mol.GetBonds():
        x0, y0 = _norm_xy(bond.GetBeginAtomIdx())
        x1, y1 = _norm_xy(bond.GetEndAtomIdx())
        mid = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
        mb_stereo = bond.GetProp("_MolFileBondStereo") if bond.HasProp("_MolFileBondStereo") else ""
        if bond.GetBondDir() in wedge_dirs or mb_stereo in ("1", "6"):
            out["wedge_dash_bond"].append(mid)
        if bond.GetBondType() == Chem.BondType.DOUBLE and bond.GetStereo() in ez_types:
            out["ez_double_bond"].append(mid)
    return out


def build_stereo_heatmap(
    keypoints: dict[str, list[tuple[float, float]]],
    grid_size: int = 12,
    sigma: float = 0.85,
) -> np.ndarray:
    """Render normalized ``keypoints`` into a ``[4, grid_size, grid_size]`` float32 heatmap."""
    channels = ("chiral_R", "chiral_S", "wedge_dash_bond", "ez_double_bond")
    heatmap = np.zeros((len(channels), grid_size, grid_size), dtype=np.float32)
    centers = (np.arange(grid_size, dtype=np.float32) + 0.5) / float(grid_size)
    yy, xx = np.meshgrid(centers, centers, indexing="ij")
    inv_2s2 = 1.0 / (2.0 * (sigma / float(grid_size)) ** 2)
    for ch_idx, name in enumerate(channels):
        for ux, uy in keypoints.get(name, ()):
            gauss = np.exp(-((xx - ux) ** 2 + (yy - uy) ** 2) * inv_2s2).astype(np.float32)
            np.maximum(heatmap[ch_idx], gauss, out=heatmap[ch_idx])
    return heatmap


def stereo_heatmap_from_meta(
    meta: dict,
    raw_size: int,
    grid_size: int = 12,
    sigma: float = 0.85,
) -> tuple[np.ndarray, bool]:
    """Build ``[4, grid_size, grid_size]`` stereo targets and a ``has_2d_supervision`` flag.

    Synthetic shard entries store ``meta["style"]`` (and optionally ``meta["molblock"]``), so
    keypoints are extracted with the exact ``RenderStyle`` and ``raw_size`` used to draw the PNG.
    Real scanned figures (``meta.get("real")``) lack ground-truth 2D atom coordinates and return
    ``(zeros, False)`` so unaligned bitmaps never inject false spatial supervision.
    """
    from ouroboros.labels import parse_labelled

    empty = np.zeros((4, grid_size, grid_size), dtype=np.float32)
    if meta.get("real"):
        return empty, False
    smiles = (meta.get("smiles") or "").strip()
    if not smiles:
        return empty, False
    style = RenderStyle(**meta["style"]) if "style" in meta else RenderStyle()
    if meta.get("molblock"):
        drawn = Chem.MolFromMolBlock(meta["molblock"], sanitize=True, removeHs=False)
        if drawn is None:
            return empty, False
        set_draw_labels(drawn)
        kp = extract_stereo_keypoints(drawn, style=style, size=raw_size)
        return build_stereo_heatmap(kp, grid_size=grid_size, sigma=sigma), True
    if meta.get("stereo") == 0 and not any(tok in smiles for tok in ("@", "/", "\\")):
        return empty, True
    mol = parse_labelled(smiles)
    if mol is None:
        return empty, False
    drawn = depict(mol, style, mirror=False)
    kp = extract_stereo_keypoints(drawn, style=style, size=raw_size)
    return build_stereo_heatmap(kp, grid_size=grid_size, sigma=sigma), True
