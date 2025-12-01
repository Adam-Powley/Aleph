from abc import ABC, abstractmethod

class Cloneable(ABC):
    @abstractmethod
    def get_clone_params(self):
        """Return a dictionary of parameters to recreate the object."""
        pass

    def clone(self):
        return self.__class__(**self.get_clone_params())
