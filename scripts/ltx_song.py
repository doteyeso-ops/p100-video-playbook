#!/usr/bin/env python3
"""LTX-2.5 image->video CONDITIONED ON A REAL AUDIO TRACK.

This is the node that was missing from the whole pipeline. The stock i2v graph feeds
LTXVEmptyLatentAudio, i.e. it tells the model "there is no audio", so the model
invents sound and has nothing to sync a mouth to. That is why every clip so far had
to be lip-synced afterwards with Wav2Lip, and why it never really landed.

Here the supplied track is encoded with the LTX audio VAE and concatenated into the
AV latent, so the sampler is generating picture *against* the audio.

    python ltx_song.py --audio song.mp3 --image tara.png --tag mot_soft \
        --seconds 8 --out songtake

Optional voice identity transfer: --ref-audio takes a ~5 s clip of the speaker you
want the vocal to sound like (LTXVReferenceAudio).
"""
import argparse
import os
import random
import shutil
import sys

sys.path.insert(0, "/home/user/p100-lab")
import p100 as H

IN_DIR = "/home/user/ComfyUI/input"


def build(tag, image, audio, w, h, frames, seed, prefix, fps,
          strength, ref_audio, identity_scale, video_cfg, audio_cfg):
    g = {
        "1": {"class_type": "UnetLoaderGGUF",
              "inputs": {"unet_name": H.MODELS["transformer"]}},
        "2": {"class_type": "P100LoadConditioning", "inputs": {"filename": tag + "_pos"}},
        "3": {"class_type": "P100LoadConditioning", "inputs": {"filename": tag + "_neg"}},
        "4": {"class_type": "LoadImage", "inputs": {"image": image}},
        "5": {"class_type": "VAELoader", "inputs": {"vae_name": H.MODELS["vae_video"]}},
        "6": {"class_type": "LTXVImgToVideo",
              "inputs": {"positive": ["2", 0], "negative": ["3", 0], "vae": ["5", 0],
                         "image": ["4", 0], "width": w, "height": h, "length": frames,
                         "batch_size": 1, "strength": strength}},

        # ---- the change: real audio instead of an empty latent ----
        "7": {"class_type": "LTXVAudioVAELoader",
              "inputs": {"ckpt_name": H.MODELS["vae_audio"]}},
        "8": {"class_type": "LoadAudio", "inputs": {"audio": audio}},
        "9": {"class_type": "LTXVAudioVAEEncode",
              "inputs": {"audio": ["8", 0], "audio_vae": ["7", 0]}},
        "15": {"class_type": "LTXVConcatAVLatent",
               "inputs": {"video_latent": ["6", 2], "audio_latent": ["9", 0]}},

        "10": {"class_type": "ManualSigmas", "inputs": {"sigmas": H.SIGMAS}},
        "11": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "12": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "13": {"class_type": "LTXVDualCFGGuider",
               "inputs": {"model": ["1", 0], "positive": ["6", 0], "negative": ["6", 1],
                          "video_cfg": video_cfg, "audio_cfg": audio_cfg}},
        "14": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["12", 0], "guider": ["13", 0], "sampler": ["11", 0],
                          "sigmas": ["10", 0], "latent_image": ["15", 0]}},
        "16": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["14", 0]}},
        "17": {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["16", 0], "vae": ["5", 0], "tile_size": 512,
                          "overlap": 64, "temporal_size": 64, "temporal_overlap": 16}},
        "18": {"class_type": "CreateVideo", "inputs": {"images": ["17", 0], "fps": fps}},
        "19": {"class_type": "SaveVideo",
               "inputs": {"video": ["18", 0], "filename_prefix": prefix, "format": "mp4"}},
        # keep the generated audio alongside the picture for inspection
        "20": {"class_type": "LTXVAudioVAEDecode",
               "inputs": {"samples": ["16", 1], "audio_vae": ["7", 0]}},
        "21": {"class_type": "SaveAudio",
               "inputs": {"audio": ["20", 0], "filename_prefix": prefix + "_av"}},
    }

    if ref_audio:
        # speaker identity transfer: model + conditioning are replaced by this node
        g["22"] = {"class_type": "LTXVReferenceAudio",
                   "inputs": {"model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0],
                              "reference_audio": ["8", 0], "audio_vae": ["7", 0],
                              "identity_guidance_scale": identity_scale,
                              "start_percent": 0.0, "end_percent": 1.0}}
        g["13"]["inputs"]["model"] = ["22", 0]
        g["13"]["inputs"]["positive"] = ["22", 1]
        g["13"]["inputs"]["negative"] = ["22", 2]
    return g


def build_t2v(tag, audio, w, h, frames, seed, prefix, fps, video_cfg, audio_cfg,
              guide=None, guide_strength=1.0):
    """Text -> person performing, conditioned on the supplied track.

    This is the shape slop.cc actually uses: the performer is GENERATED, not an
    animated still. Animating a still only ever nudges a mouth, because the model is
    pinned to the reference frame. With an empty video latent the model is free to
    build someone who is actually singing, and the audio latent tells it what.

    guide: optional reference image pinned into the latent at frame 0 so the
    generated performer matches a specific character (LTXVAddGuide).
    """
    g = {
        "1": {"class_type": "UnetLoaderGGUF",
              "inputs": {"unet_name": H.MODELS["transformer"]}},
        "2": {"class_type": "P100LoadConditioning", "inputs": {"filename": tag + "_pos"}},
        "3": {"class_type": "P100LoadConditioning", "inputs": {"filename": tag + "_neg"}},
        # frame_rate on the conditioning is what tells the model the temporal scale
        "4": {"class_type": "LTXVConditioning",
              "inputs": {"positive": ["2", 0], "negative": ["3", 0], "frame_rate": fps}},
        "5": {"class_type": "EmptyLTXVLatentVideo",
              "inputs": {"width": w, "height": h, "length": frames, "batch_size": 1}},

        # ---- real audio in place of the empty audio latent ----
        "6": {"class_type": "LTXVAudioVAELoader",
              "inputs": {"ckpt_name": H.MODELS["vae_audio"]}},
        "7": {"class_type": "LoadAudio", "inputs": {"audio": audio}},
        "8": {"class_type": "LTXVAudioVAEEncode",
              "inputs": {"audio": ["7", 0], "audio_vae": ["6", 0]}},
        "9": {"class_type": "LTXVConcatAVLatent",
              "inputs": {"video_latent": ["5", 0], "audio_latent": ["8", 0]}},

        "19": {"class_type": "VAELoader", "inputs": {"vae_name": H.MODELS["vae_video"]}},
        "10": {"class_type": "ManualSigmas", "inputs": {"sigmas": H.SIGMAS}},
        "11": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler_ancestral"}},
        "12": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "13": {"class_type": "LTXVDualCFGGuider",
               "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["4", 1],
                          "video_cfg": video_cfg, "audio_cfg": audio_cfg}},
        "14": {"class_type": "SamplerCustomAdvanced",
               "inputs": {"noise": ["12", 0], "guider": ["13", 0], "sampler": ["11", 0],
                          "sigmas": ["10", 0], "latent_image": ["9", 0]}},
        "15": {"class_type": "LTXVSeparateAVLatent", "inputs": {"av_latent": ["14", 0]}},
        "16": {"class_type": "VAEDecodeTiled",
               "inputs": {"samples": ["15", 0], "vae": ["19", 0], "tile_size": 512,
                          "overlap": 64, "temporal_size": 64, "temporal_overlap": 16}},
        "17": {"class_type": "CreateVideo", "inputs": {"images": ["16", 0], "fps": fps}},
        "18": {"class_type": "SaveVideo",
               "inputs": {"video": ["17", 0], "filename_prefix": prefix, "format": "mp4"}},
        "20": {"class_type": "LTXVAudioVAEDecode",
               "inputs": {"samples": ["15", 1], "audio_vae": ["6", 0]}},
        "21": {"class_type": "SaveAudio",
               "inputs": {"audio": ["20", 0], "filename_prefix": prefix + "_av"}},
    }

    if guide:
        # pin the character at frame 0; the model generates forward from it
        g["30"] = {"class_type": "LoadImage", "inputs": {"image": guide}}
        g["31"] = {"class_type": "LTXVAddGuide",
                   "inputs": {"positive": ["4", 0], "negative": ["4", 1],
                              "vae": ["19", 0], "latent": ["5", 0],
                              "image": ["30", 0], "frame_idx": 0,
                              "strength": guide_strength}}
        g["9"]["inputs"]["video_latent"] = ["31", 2]
        g["13"]["inputs"]["positive"] = ["31", 0]
        g["13"]["inputs"]["negative"] = ["31", 1]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, help="track to condition on (bytes get copied into ComfyUI/input)")
    ap.add_argument("--image", default=None,
                    help="character still already in ComfyUI/input (omit for t2v: model generates the performer)")
    ap.add_argument("--prompt", default=None, help="scene prompt, required when --image is omitted")
    ap.add_argument("--tag", required=True, help="existing scene/motion conditioning tag")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--fps", type=float, default=24.0)
    ap.add_argument("--w", type=int, default=512)
    ap.add_argument("--h", type=int, default=896)
    ap.add_argument("--strength", type=float, default=0.90)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="songtake")
    ap.add_argument("--ref-audio", action="store_true",
                    help="also run LTXVReferenceAudio (speaker identity transfer)")
    ap.add_argument("--guide", default=None,
                    help="character reference image (in ComfyUI/input), pinned at frame 0 to lock identity")
    ap.add_argument("--guide-strength", type=float, default=1.0)
    ap.add_argument("--identity-scale", type=float, default=3.0)
    ap.add_argument("--video-cfg", type=float, default=1.0)
    ap.add_argument("--audio-cfg", type=float, default=1.0)
    a = ap.parse_args()

    if not (a.w % 32 == 0 and a.h % 32 == 0):
        sys.exit("w/h must be multiples of 32")

    # LoadAudio resolves names against ComfyUI/input
    base = os.path.basename(a.audio)
    dst = os.path.join(IN_DIR, base)
    if os.path.abspath(a.audio) != dst:
        shutil.copy2(a.audio, dst)

    t2v = a.image is None
    if t2v:
        if not a.prompt:
            sys.exit("--prompt is required when --image is omitted (text-to-video)")
        # t2v needs its own encoded conditioning for this prompt
        if H.ensure_cond(a.prompt, a.tag, a.fps):
            H.free_models()
    else:
        if not os.path.exists(os.path.join(IN_DIR, a.image)):
            sys.exit(f"image not in {IN_DIR}: {a.image}")
        if not os.path.exists(os.path.join(H.COND_DIR, a.tag + "_pos.pt")):
            sys.exit(f"no conditioning for tag {a.tag}")

    frames = H.frames_for(a.seconds, a.fps)
    seed = a.seed if a.seed is not None else random.randint(1, 10 ** 9)
    mode = "text->performer" if t2v else "image->video"
    print(f"[song-{mode}] {'t2v' if t2v else a.image} {a.w}x{a.h} {frames}f @{a.fps}fps  tag={a.tag}")
    print(f"[song-{mode}] audio={base}  ref_audio={a.ref_audio}  seed={seed}")

    if t2v:
        if a.guide and not os.path.exists(os.path.join(IN_DIR, a.guide)):
            sys.exit(f"guide image not in {IN_DIR}: {a.guide}")
        g = build_t2v(a.tag, base, a.w, a.h, frames, seed, a.out, a.fps,
                      a.video_cfg, a.audio_cfg, a.guide, a.guide_strength)
    else:
        g = build(a.tag, a.image, base, a.w, a.h, frames, seed, a.out, a.fps,
                  a.strength, a.ref_audio, a.identity_scale, a.video_cfg, a.audio_cfg)
    H.submit(g, "song-av")
    H.free_models()


if __name__ == "__main__":
    main()
