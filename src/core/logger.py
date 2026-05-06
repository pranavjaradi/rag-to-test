import logging
import sys

def get_logger(name: str = "RAG"):
    """
    Creates and configures a centralized logger for the framework.
    """
    logger = logging.getLogger(name)
    
    # Prevent adding multiple handlers if get_logger is called multiple times
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        
        # Console handler
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(logging.INFO)
        
        # Formatter: [2026-05-06 18:10:00] [INFO] [module] Message
        formatter = logging.Formatter(
            '%(asctime)s - [%(levelname)s] - %(name)s: %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        
        # Optional: Prevent propagation to root logger
        logger.propagate = False
        
    return logger
