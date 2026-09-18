import argparse
import logging
import os
from pathlib import Path
from typing import Optional, Union, List

import cv2
from ultralytics import YOLO


logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def load_model(model_path: Union[str, Path], device: str = 'cpu') -> YOLO:
    """Load YOLO model from path.
    
    Args:
        model_path: Path to model weights file
        device: Device to run inference on ('cpu', 'cuda', 'mps', etc.)
    
    Returns:
        Loaded YOLO model
    """
    logger.info(f"Loading model from: {model_path}")
    model = YOLO(str(model_path))
    model.to(device)
    logger.info(f"Model loaded on {device}")
    logger.info(f"Classes: {model.names}")
    return model


def get_video_codec(codec_name: str) -> int:
    """Get OpenCV video codec with fallback options.
    
    Args:
        codec_name: Preferred codec name ('mp4v', 'XVID', 'MJPG', 'H264')
    
    Returns:
        VideoWriter_fourcc codec code
    """
    codecs = [codec_name, 'mp4v', 'XVID', 'MJPG', 'avc1', 'H264']
    
    for codec in codecs:
        try:
            fourcc = cv2.VideoWriter_fourcc(*codec)
            return fourcc
        except:
            continue
    
    logger.warning(f"Could not create codec {codec_name}, using default")
    return cv2.VideoWriter_fourcc(*'mp4v')


def predict_image(
    model: YOLO,
    image_path: Path,
    output_dir: Path,
    conf_threshold: float = 0.25,
    save: bool = True
) -> Optional[cv2.typing.MatLike]:
    """Run inference on a single image.
    
    Args:
        model: Loaded YOLO model
        image_path: Path to input image
        output_dir: Directory to save results
        conf_threshold: Confidence threshold for detections
        save: Whether to save annotated image
    
    Returns:
        Annotated image array or None if error occurred
    """
    image = cv2.imread(str(image_path))
    if image is None:
        logger.error(f"Could not read image: {image_path}")
        return None
    
    results = model(image, conf=conf_threshold, verbose=False)
    annotated_image = results[0].plot()
    
    if save:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"pred_{image_path.name}"
        cv2.imwrite(str(output_path), annotated_image)
        logger.info(f"Saved annotated image to: {output_path}")
    
    logger.info(f"Results for {image_path.name}:")
    for result in results:
        for box in result.boxes:
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            class_name = result.names[cls_id] if result.names else f"class_{cls_id}"
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            logger.info(f"  {class_name}: {conf:.3f} | Box: [{x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}]")
    
    return annotated_image


def predict_directory(
    model: YOLO,
    input_dir: Path,
    output_dir: Path,
    conf_threshold: float = 0.25,
    show: bool = False,
    save: bool = True,
    display_delay: int = 0
) -> None:
    """Run inference on all images in a directory.
    
    Args:
        model: Loaded YOLO model
        input_dir: Directory containing input images
        output_dir: Directory to save results
        conf_threshold: Confidence threshold for detections
        show: Whether to display results in real-time
        save: Whether to save results to disk
        display_delay: Delay between images when showing (ms), 0 waits for keypress
    """
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    
    if save:
        output_dir.mkdir(parents=True, exist_ok=True)
    
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff', '.tif'}
    image_files = [f for f in input_dir.iterdir() if f.suffix.lower() in image_extensions]
    
    if not image_files:
        logger.warning(f"No images found in {input_dir}")
        return
    
    logger.info(f"Found {len(image_files)} images in {input_dir}")
    
    for idx, image_path in enumerate(sorted(image_files), 1):
        logger.info(f"[{idx}/{len(image_files)}] Processing: {image_path.name}")
        
        image = cv2.imread(str(image_path))
        if image is None:
            logger.error(f"Could not read image: {image_path}")
            continue
        
        results = model(image, conf=conf_threshold, verbose=False)
        annotated_image = results[0].plot()
        
        if save:
            output_path = output_dir / f"pred_{image_path.name}"
            cv2.imwrite(str(output_path), annotated_image)
            logger.info(f"Saved: {output_path}")
        
        if show:
            cv2.imshow('YOLO Inference - Press Q to quit, Space for next', annotated_image)
            key = cv2.waitKey(display_delay) if display_delay > 0 else cv2.waitKey(0)
            if key == ord('q') or key == ord('Q'):
                logger.info("User interrupted display")
                cv2.destroyAllWindows()
                break
    
    if show:
        cv2.destroyAllWindows()
    
    if save:
        logger.info(f"All results saved to: {output_dir}")


def predict_video(
    model: YOLO,
    video_path: Path,
    output_path: Path,
    conf_threshold: float = 0.25,
    show: bool = False,
    codec: str = 'mp4v',
    batch_size: int = 1
) -> None:
    """Run inference on a video file.
    
    Args:
        model: Loaded YOLO model
        video_path: Path to input video
        output_path: Path to save output video
        conf_threshold: Confidence threshold for detections
        show: Whether to display results in real-time
        codec: Video codec for output
        batch_size: Number of frames to process at once (1-4)
    """
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        logger.error(f"Could not open video: {video_path}")
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    fourcc = get_video_codec(codec)
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))
    
    frame_count = 0
    processed_frames = 0
    log_interval = max(1, total_frames // 10)
    
    logger.info(f"Processing video: {video_path.name}")
    logger.info(f"Resolution: {width}x{height}, FPS: {fps}, Total frames: {total_frames}")
    logger.info(f"Output codec: {codec}, Batch size: {batch_size}")
    
    frame_buffer = []
    
    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_buffer.append(frame)
            
            if len(frame_buffer) == batch_size or not cap.isOpened():
                results = model(frame_buffer, conf=conf_threshold, verbose=False)
                
                for i, annotated_frame in enumerate(results):
                    frame_plot = annotated_frame.plot()
                    out.write(frame_plot)
                    processed_frames += 1
                    
                    if processed_frames % log_interval == 0:
                        logger.info(f"Processed {processed_frames}/{total_frames} frames")
                    
                    if show:
                        cv2.imshow('YOLO Inference - Press Q to quit', frame_plot)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            raise KeyboardInterrupt()
                
                frame_buffer = []
            
            frame_count += 1
        
        logger.info(f"Video processing complete: {output_path}")
        logger.info(f"Processed {processed_frames} frames")
    
    except KeyboardInterrupt:
        logger.info("Video processing interrupted by user")
    
    finally:
        cap.release()
        out.release()
        cv2.destroyAllWindows()


def find_available_models() -> List[Path]:
    """Find all available trained models in the runs directory.
    
    Returns:
        List of paths to best.pt model files
    """
    models = list(Path('runs').rglob('best.pt'))
    return sorted(models)


def parse_arguments() -> argparse.Namespace:
    """Parse command line arguments.
    
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description='YOLO Inference Script with improved features',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        '--model',
        type=str,
        default=None,
        help='Path to trained model weights (default: auto-detect from runs/)'
    )
    
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to input image, directory, or video'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='inference_results',
        help='Path to output directory'
    )
    
    parser.add_argument(
        '--conf',
        type=float,
        default=0.25,
        help='Confidence threshold (0.0-1.0)'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cpu',
        choices=['cpu', 'cuda', 'mps', 'auto'],
        help='Device to run inference on'
    )
    
    parser.add_argument(
        '--show',
        action='store_true',
        help='Show results in real-time'
    )
    
    parser.add_argument(
        '--no-save',
        action='store_true',
        help='Do not save results to disk'
    )
    
    parser.add_argument(
        '--display-delay',
        type=int,
        default=0,
        help='Display delay in ms (0 waits for keypress)'
    )
    
    parser.add_argument(
        '--codec',
        type=str,
        default='mp4v',
        help='Video codec for output (mp4v, XVID, MJPG, H264)'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=1,
        choices=range(1, 9),
        help='Number of frames to process at once (video only, 1-8)'
    )
    
    parser.add_argument(
        '--log-level',
        type=str,
        default='INFO',
        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
        help='Logging level'
    )
    
    return parser.parse_args()


def main() -> None:
    """Main inference function."""
    args = parse_arguments()
    
    logging.getLogger().setLevel(getattr(logging, args.log_level))
    
    # Auto-detect model if not specified
    model_path = args.model
    if model_path is None:
        available = find_available_models()
        if available:
            model_path = available[-1]  # Use most recent
            logger.info(f"Auto-selected model: {model_path}")
        else:
            logger.error("No trained model found. Run training first or specify --model")
            return
    
    if not os.path.exists(model_path):
        logger.error(f"Model file not found: {model_path}")
        logger.info("Available models:")
        for model_path in find_available_models():
            logger.info(f"  {model_path}")
        return
    
    try:
        device = 'cpu'
        if args.device == 'auto':
            import torch
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            device = args.device
        
        model = load_model(args.model, device=device)
        
        input_path = Path(args.input)
        
        if not input_path.exists():
            logger.error(f"Input path does not exist: {input_path}")
            return
        
        save = not args.no_save
        
        if input_path.is_file():
            if input_path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tiff', '.tif'}:
                result = predict_image(
                    model, input_path, args.output,
                    conf_threshold=args.conf,
                    save=save
                )
                if args.show and result is not None:
                    cv2.imshow('YOLO Inference - Press any key to close', result)
                    cv2.waitKey(0)
                    cv2.destroyAllWindows()
            elif input_path.suffix.lower() in {'.mp4', '.avi', '.mov', '.mkv', '.flv', '.wmv'}:
                output_video = Path(args.output) / f"pred_{input_path.name}"
                predict_video(
                    model, input_path, output_video,
                    conf_threshold=args.conf,
                    show=args.show,
                    codec=args.codec,
                    batch_size=args.batch_size
                )
            else:
                logger.error(f"Unsupported file format: {input_path.suffix}")
        elif input_path.is_dir():
            predict_directory(
                model, input_path, args.output,
                conf_threshold=args.conf,
                show=args.show,
                save=save,
                display_delay=args.display_delay
            )
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Error during inference: {e}", exc_info=True)


if __name__ == '__main__':
    main()
