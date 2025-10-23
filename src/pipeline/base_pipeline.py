from abc import ABC, abstractmethod
from typing import Any


class BasePipeline(ABC):
    """
    Base abstract class for all pipelines
    """

    @abstractmethod
    def run(self, **kwargs) -> Any:
        """
        Execute the pipeline

        Args:
            **kwargs: Pipeline-specific input parameters

        Returns:
            Pipeline execution result
        """
        pass

    def __call__(self, **kwargs) -> Any:
        """
        Make pipeline callable
        """
        return self.run(**kwargs)
