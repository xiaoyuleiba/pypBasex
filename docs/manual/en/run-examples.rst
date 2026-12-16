Run the examples
================

Download the :download:`complete example script <../examples/workflows.py>`.
In the folder where you saved it, run:

.. code-block:: bash

   python -m pip install pypbasex matplotlib
   python workflows.py --output pypbasex-figures

The following excerpt shows where sampling and the solver are applied:
``transform()`` handles sampling internally. The figure script accesses
the sampled arrays separately so that the intermediate curves can be seen.

.. literalinclude:: ../examples/workflows.py
   :language: python
   :start-after: # begin-analysis
   :end-before: # end-analysis
