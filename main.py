#!/usr/bin/env python3
"""Entry point for Sleepless Guard security monitor."""

import argparse
import yaml
from pathlib import Path
from src.monitor import SecurityMonitor


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    config_file = Path(config_path)
    if config_file.exists():
        with open(config_file, 'r') as f:
            return yaml.safe_load(f)
    return {}


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Sleepless Guard - Security Monitor")
    parser.add_argument(
        "--config", "-c",
        default="config.yaml",
        help="Path to configuration file"
    )
    parser.add_argument(
        "--camera", "-cam",
        type=int,
        default=None,
        help="Camera device ID (overrides config)"
    )
    parser.add_argument(
        "--no-debug",
        action="store_true",
        help="Disable debug visualization"
    )
    parser.add_argument(
        "--whitelist",
        default=None,
        help="Path to whitelist directory (overrides config)"
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Override with command line arguments
    if args.camera is not None:
        config['camera_id'] = args.camera
    if args.whitelist is not None:
        config['whitelist_dir'] = args.whitelist
    
    # Create and run monitor
    monitor = SecurityMonitor(
        config=config,
        debug=not args.no_debug
    )
    
    try:
        monitor.run(camera_id=config.get('camera_id', 0))
    finally:
        monitor.cleanup()


if __name__ == "__main__":
    main()
