use std::collections::{HashMap, HashSet};
use std::fs;

use anyhow::{Context, Result};
use clap::Parser;
use opencv::core::{Point, Scalar};
use opencv::imgproc;
use opencv::prelude::*;
use opencv::videoio;
use serde::Deserialize;

#[derive(Parser, Debug)]
#[command(author, version, about = "Rust video annotator (phase/status overlay)")]
struct Args {
    #[arg(long)]
    input_video: String,
    #[arg(long)]
    output_video: String,
    #[arg(long)]
    metadata_json: String,
}

#[derive(Deserialize, Debug)]
struct AnnotationMeta {
    fps_out: f64,
    phase_labels: Vec<String>,
    stage_labels_ascii: Vec<String>,
    shot_ids: Vec<i32>,
    release_frames: Vec<usize>,
    frame_pose_confidence: Option<Vec<f32>>,
    freeze_mask: Option<Vec<f32>>,
    per_shot_score: HashMap<String, f32>,
    reference_shot_id: i32,
}

fn draw_label_block(frame: &mut Mat, lines: &[String]) -> Result<()> {
    let width = frame.cols();
    let x0 = 20;
    let y0 = 20;
    let line_h = 22;
    let pad = 10;
    let box_w = std::cmp::min(width - 2 * x0, 560);
    let box_h = pad * 2 + (lines.len() as i32) * line_h;

    let overlay_color = Scalar::new(25.0, 25.0, 25.0, 0.0);
    imgproc::rectangle(
        frame,
        opencv::core::Rect::new(x0, y0, box_w, box_h),
        overlay_color,
        -1,
        imgproc::LINE_AA,
        0,
    )?;

    let mut y = y0 + pad + 15;
    for line in lines {
        imgproc::put_text(
            frame,
            line,
            Point::new(x0 + pad, y),
            imgproc::FONT_HERSHEY_SIMPLEX,
            0.55,
            Scalar::new(245.0, 245.0, 245.0, 0.0),
            2,
            imgproc::LINE_AA,
            false,
        )?;
        y += line_h;
    }
    Ok(())
}

fn stage_or_unknown(meta: &AnnotationMeta, idx: usize) -> String {
    meta.stage_labels_ascii
        .get(idx)
        .cloned()
        .unwrap_or_else(|| "unknown".to_string())
}

fn phase_or_unknown(meta: &AnnotationMeta, idx: usize) -> String {
    meta.phase_labels
        .get(idx)
        .cloned()
        .unwrap_or_else(|| "unknown".to_string())
}

fn shot_or_unknown(meta: &AnnotationMeta, idx: usize) -> i32 {
    *meta.shot_ids.get(idx).unwrap_or(&-1)
}

fn get_score(meta: &AnnotationMeta, shot_id: i32) -> Option<f32> {
    if shot_id < 0 {
        return None;
    }
    if let Some(v) = meta.per_shot_score.get(&shot_id.to_string()) {
        return Some(*v);
    }
    None
}

fn main() -> Result<()> {
    let args = Args::parse();
    let meta_raw =
        fs::read_to_string(&args.metadata_json).with_context(|| format!("read {}", args.metadata_json))?;
    let meta: AnnotationMeta = serde_json::from_str(&meta_raw).context("parse metadata json")?;
    let release_set: HashSet<usize> = meta.release_frames.iter().copied().collect();

    let mut cap = videoio::VideoCapture::from_file(&args.input_video, videoio::CAP_ANY)
        .with_context(|| format!("open input video {}", args.input_video))?;
    if !cap.is_opened()? {
        anyhow::bail!("video capture not opened: {}", args.input_video);
    }

    let width = cap.get(videoio::CAP_PROP_FRAME_WIDTH)? as i32;
    let height = cap.get(videoio::CAP_PROP_FRAME_HEIGHT)? as i32;
    let fps_in = cap.get(videoio::CAP_PROP_FPS)?;
    let fps_out = if meta.fps_out > 1.0 {
        meta.fps_out
    } else if fps_in > 1.0 {
        fps_in
    } else {
        30.0
    };

    let fourcc = videoio::VideoWriter::fourcc('m', 'p', '4', 'v')?;
    let mut writer = videoio::VideoWriter::new(
        &args.output_video,
        fourcc,
        fps_out,
        opencv::core::Size::new(width, height),
        true,
    )
    .with_context(|| format!("open output video writer {}", args.output_video))?;
    if !writer.is_opened()? {
        anyhow::bail!("video writer not opened: {}", args.output_video);
    }

    let mut frame = Mat::default();
    let mut frame_idx: usize = 0;

    loop {
        let ok = cap.read(&mut frame)?;
        if !ok || frame.empty() {
            break;
        }

        let phase = phase_or_unknown(&meta, frame_idx);
        let stage = stage_or_unknown(&meta, frame_idx);
        let shot_id = shot_or_unknown(&meta, frame_idx);
        let is_release = release_set.contains(&frame_idx);
        let conf = meta
            .frame_pose_confidence
            .as_ref()
            .and_then(|v| v.get(frame_idx).copied())
            .unwrap_or(0.0);
        let frozen = meta
            .freeze_mask
            .as_ref()
            .and_then(|v| v.get(frame_idx).copied())
            .unwrap_or(0.0)
            > 0.5;

        let mut lines = vec![
            format!("Frame: {}", frame_idx),
            format!("Time: {:.2}s", (frame_idx as f64) / fps_out.max(1e-6)),
            format!("Stage: {}", stage),
            format!("Phase: {}", phase),
            format!("Shot: {}", if shot_id >= 0 { shot_id.to_string() } else { "N/A".to_string() }),
            format!("PoseConf: {:.3} | Frozen: {}", conf, if frozen { "Y" } else { "N" }),
        ];

        if let Some(score) = get_score(&meta, shot_id) {
            let ref_tag = if shot_id == meta.reference_shot_id { " (ref)" } else { "" };
            lines.push(format!("Shot diff score: {:.3}{}", score, ref_tag));
        }
        if is_release {
            lines.push("Event: RELEASE".to_string());
        }

        draw_label_block(&mut frame, &lines)?;

        if is_release {
            imgproc::rectangle(
                &mut frame,
                opencv::core::Rect::new(0, 0, width - 1, height - 1),
                Scalar::new(20.0, 20.0, 230.0, 0.0),
                5,
                imgproc::LINE_AA,
                0,
            )?;
        } else if frozen {
            imgproc::rectangle(
                &mut frame,
                opencv::core::Rect::new(0, 0, width - 1, height - 1),
                Scalar::new(40.0, 180.0, 245.0, 0.0),
                3,
                imgproc::LINE_AA,
                0,
            )?;
        }

        writer.write(&frame)?;
        frame_idx += 1;
    }

    writer.release()?;
    cap.release()?;
    Ok(())
}
