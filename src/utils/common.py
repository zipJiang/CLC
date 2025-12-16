""" Common utilities that can be applied at multiple places in the project. """


from typing import Any, TypeVar
from collections.abc import Callable
from tqdm import tqdm


T = TypeVar("T")


def batched(
    items: list[T],
    batch_size: int
) -> list[list[T]]:
    """
    """

    return [
        items[i:i+batch_size]
        for i in range(0, len(items), batch_size)
    ]


def paginate_func(
    items: list[Any],
    page_size: int,
    func: Callable[..., T],
    combination: Callable[[list[T]], T],
    silent: bool = False
) -> T:

    results = []

    iterator = range(0, len(items), page_size)
    if not silent:
        iterator = tqdm(iterator, desc="Paginating")

    for i in iterator:
        results.append(
            func(
                items[i:i+page_size]
            )
        )

    return combination(results)
